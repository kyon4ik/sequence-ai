use std::path::Path;

use burn::{
    module::Module,
    nn::{
        Linear, LinearConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    store::ModuleRecord,
    tensor::{Bytes, Device, Tensor, TensorData, activation::relu},
};
use burn_pack::{Reader, Writer};
use rand::{
    Rng,
    distr::{Distribution, weighted::WeightedIndex},
};
use sequence_agents::Policy;
use sequence_game::{Action, BOARD_SIZE, PlayerView};
use serde::{Deserialize, Serialize};

use crate::Result;

use super::observation::{
    Architecture, BOARD_CHANNELS, CONTEXT_FEATURES, EXCHANGE_ACTIONS, HISTORY_FEATURES,
    LEGACY_ACTIONS, Observation, PLAY_PLANES, SPATIAL_BOARD_CHANNELS, SPATIAL_CONTEXT_FEATURES,
    SQUARES,
};

const CHANNELS: usize = 32;
const HIDDEN: usize = 128;
const HISTORY_METADATA: &str = "sequence.move_history.v1";
const ARCHITECTURE_METADATA: &str = "sequence.architecture.v1";

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum MoveHistory {
    #[default]
    Disabled,
    Zeroed,
    Opponent,
}

impl MoveHistory {
    pub(super) fn is_disabled(&self) -> bool {
        *self == Self::Disabled
    }

    fn feature_count(self) -> usize {
        CONTEXT_FEATURES + HISTORY_FEATURES * usize::from(!self.is_disabled())
    }
}

#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant, reason = "Burn modules cannot be boxed")]
pub enum Network {
    Legacy(LegacyNetwork),
    Spatial(SpatialNetwork),
}

#[derive(Module, Debug)]
pub struct LegacyNetwork {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    hidden: Linear,
    output: Linear,
    #[module(skip)]
    move_history: MoveHistory,
}

#[derive(Module, Debug)]
pub struct SpatialNetwork {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    context: Linear,
    play: Conv2d,
    exchange_hidden: Linear,
    exchange: Linear,
    play_context: Option<Linear>,
}

#[derive(Clone, Copy, Serialize)]
pub struct ParameterCounts {
    pub trainable_parameters: usize,
    pub weights: usize,
    pub biases: usize,
}

fn board_conv(inputs: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([inputs, CHANNELS], [3, 3])
        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
        .init(device)
}

impl Network {
    pub(super) fn new(
        device: &Device,
        architecture: Architecture,
        move_history: MoveHistory,
    ) -> Self {
        match architecture {
            Architecture::Legacy => Self::Legacy(LegacyNetwork::new(device, move_history)),
            Architecture::Spatial | Architecture::SpatialGlobal => Self::Spatial(
                SpatialNetwork::new(device, architecture == Architecture::SpatialGlobal),
            ),
        }
    }

    pub(super) fn architecture(&self) -> Architecture {
        match self {
            Self::Legacy(_) => Architecture::Legacy,
            Self::Spatial(model) if model.play_context.is_some() => Architecture::SpatialGlobal,
            Self::Spatial(_) => Architecture::Spatial,
        }
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let reader = Reader::from_file(path)?;
        let metadata = reader.metadata();
        let architecture = match metadata.get(ARCHITECTURE_METADATA).map(String::as_str) {
            None => Architecture::Legacy,
            Some("spatial") => Architecture::Spatial,
            Some("spatial_global") => Architecture::SpatialGlobal,
            Some(mode) => {
                return Err(format!("unknown checkpoint architecture {mode:?}").into());
            }
        };
        let move_history = match metadata.get(HISTORY_METADATA).map(String::as_str) {
            None => MoveHistory::Disabled,
            Some("zeroed") => MoveHistory::Zeroed,
            Some("opponent") => MoveHistory::Opponent,
            Some(mode) => {
                return Err(format!("unknown checkpoint move history mode {mode:?}").into());
            }
        };
        Ok(Self::new(device, architecture, move_history)
            .load_checkpoint(ModuleRecord::load(path)?)?
            .valid())
    }

    pub(super) fn load_checkpoint(self, record: ModuleRecord) -> Result<Self> {
        // Record the inner network directly to preserve the legacy tensor names.
        Ok(match self {
            Self::Legacy(model) => Self::Legacy(model.try_load_record(record)?),
            Self::Spatial(model) => Self::Spatial(model.try_load_record(record)?),
        })
    }

    pub(super) fn checkpoint(&self) -> Result<Bytes> {
        let (record, metadata) = match self.valid() {
            Self::Legacy(model) => {
                let metadata = match model.move_history {
                    MoveHistory::Disabled => None,
                    MoveHistory::Zeroed => Some((HISTORY_METADATA, "zeroed")),
                    MoveHistory::Opponent => Some((HISTORY_METADATA, "opponent")),
                };
                (model.into_record(), metadata)
            }
            Self::Spatial(model) => {
                let metadata = if model.play_context.is_some() {
                    "spatial_global"
                } else {
                    "spatial"
                };
                (model.into_record(), Some((ARCHITECTURE_METADATA, metadata)))
            }
        };
        let bytes = record.into_bytes()?;
        match metadata {
            None => Ok(bytes),
            Some((key, value)) => {
                let tensors = Reader::from_bytes(bytes)?.into_tensors()?;
                Ok(Writer::new(tensors)
                    .with_metadata(key, value)
                    .into_bytes()?)
            }
        }
    }

    pub(super) fn observe(&self, view: &PlayerView<'_>) -> Observation {
        let history =
            matches!(self, Self::Legacy(model) if model.move_history == MoveHistory::Opponent);
        Observation::new(view, history)
    }

    pub fn parameter_counts(&self) -> ParameterCounts {
        let trainable_parameters = self.num_params();
        let biases = match self {
            Self::Legacy(model) => {
                model.conv1.bias.num_params()
                    + model.conv2.bias.num_params()
                    + model.conv3.bias.num_params()
                    + model.hidden.bias.num_params()
                    + model.output.bias.num_params()
            }
            Self::Spatial(model) => {
                model.conv1.bias.num_params()
                    + model.conv2.bias.num_params()
                    + model.conv3.bias.num_params()
                    + model.context.bias.num_params()
                    + model.play.bias.num_params()
                    + model.exchange_hidden.bias.num_params()
                    + model.exchange.bias.num_params()
                    + model
                        .play_context
                        .as_ref()
                        .map_or(0, |layer| layer.bias.num_params())
            }
        };
        ParameterCounts {
            trainable_parameters,
            weights: trainable_parameters - biases,
            biases,
        }
    }

    pub fn forward<'a>(
        &self,
        observations: impl ExactSizeIterator<Item = &'a Observation>,
        device: &Device,
    ) -> Tensor<2> {
        match self {
            Self::Legacy(model) => model.forward(observations, device),
            Self::Spatial(model) => model.forward(observations, device),
        }
    }

    pub fn greedy_action(
        &self,
        view: &PlayerView<'_>,
        observation: &Observation,
        device: &Device,
    ) -> Action {
        let scores = self.action_scores(observation, device);
        let scores = scores.as_slice::<f32>().expect("DQN scores are f32");

        self.architecture()
            .legal_choices(&view.legal_actions)
            .max_by(|&(first, _), &(second, _)| {
                scores[first]
                    .total_cmp(&scores[second])
                    .then_with(|| second.cmp(&first))
            })
            .map(|(_, action)| action)
            .expect("a DQN decision has a scored legal action")
    }

    pub fn sample_action(
        &self,
        view: &PlayerView<'_>,
        observation: &Observation,
        device: &Device,
        temperature: f64,
        rng: &mut impl Rng,
    ) -> Result<Action> {
        let scores = self.action_scores(observation, device);
        let scores = scores.as_slice::<f32>().expect("DQN scores are f32");
        sample_legal_action(
            self.architecture(),
            &view.legal_actions,
            scores,
            temperature,
            rng,
        )
    }

    pub(super) fn action_scores(&self, observation: &Observation, device: &Device) -> TensorData {
        self.forward(std::iter::once(observation), device)
            .into_data()
    }
}

impl LegacyNetwork {
    fn new(device: &Device, move_history: MoveHistory) -> Self {
        Self {
            conv1: board_conv(BOARD_CHANNELS, device),
            conv2: board_conv(CHANNELS, device),
            conv3: board_conv(CHANNELS, device),
            hidden: LinearConfig::new(CHANNELS * SQUARES + move_history.feature_count(), HIDDEN)
                .init(device),
            output: LinearConfig::new(HIDDEN, LEGACY_ACTIONS).init(device),
            move_history,
        }
    }

    fn forward<'a>(
        &self,
        observations: impl ExactSizeIterator<Item = &'a Observation>,
        device: &Device,
    ) -> Tensor<2> {
        let count = observations.len();
        let feature_count = self.move_history.feature_count();
        let mut boards = Vec::with_capacity(count * BOARD_CHANNELS * SQUARES);
        let mut features = Vec::with_capacity(count * feature_count);
        for observation in observations {
            boards.extend_from_slice(&observation.board);
            features.extend_from_slice(&observation.features);
            let start = features.len();
            features.resize(start + feature_count - CONTEXT_FEATURES, 0.0);
            if self.move_history == MoveHistory::Opponent {
                observation.write_history(&mut features[start..]);
            }
        }

        let boards = Tensor::from_data(
            TensorData::new(boards, [count, BOARD_CHANNELS, BOARD_SIZE, BOARD_SIZE]),
            device,
        );
        let features = Tensor::from_data(TensorData::new(features, [count, feature_count]), device);
        let board = relu(self.conv1.forward(boards));
        let board = relu(self.conv2.forward(board));
        let board = relu(self.conv3.forward(board)).flatten(1, 3);
        let hidden = relu(self.hidden.forward(Tensor::cat(vec![board, features], 1)));
        self.output.forward(hidden)
    }
}

impl SpatialNetwork {
    fn new(device: &Device, global_play_context: bool) -> Self {
        Self {
            conv1: board_conv(SPATIAL_BOARD_CHANNELS, device),
            conv2: board_conv(CHANNELS, device),
            conv3: board_conv(CHANNELS, device),
            context: LinearConfig::new(SPATIAL_CONTEXT_FEATURES, CHANNELS).init(device),
            play: Conv2dConfig::new([CHANNELS, PLAY_PLANES], [1, 1]).init(device),
            exchange_hidden: LinearConfig::new(CHANNELS * SQUARES, HIDDEN).init(device),
            exchange: LinearConfig::new(HIDDEN, EXCHANGE_ACTIONS).init(device),
            play_context: global_play_context
                .then(|| LinearConfig::new(HIDDEN, CHANNELS).init(device)),
        }
    }

    fn forward<'a>(
        &self,
        observations: impl ExactSizeIterator<Item = &'a Observation>,
        device: &Device,
    ) -> Tensor<2> {
        let count = observations.len();
        let mut boards = Vec::with_capacity(count * SPATIAL_BOARD_CHANNELS * SQUARES);
        let mut features = Vec::with_capacity(count * SPATIAL_CONTEXT_FEATURES);
        for observation in observations {
            observation.write_spatial_board(&mut boards);
            features.extend(observation.spatial_features());
        }

        let boards = Tensor::from_data(
            TensorData::new(
                boards,
                [count, SPATIAL_BOARD_CHANNELS, BOARD_SIZE, BOARD_SIZE],
            ),
            device,
        );
        let features = Tensor::<2>::from_data(
            TensorData::new(features, [count, SPATIAL_CONTEXT_FEATURES]),
            device,
        );
        let context = self
            .context
            .forward(features)
            .reshape([count, CHANNELS, 1, 1]);
        let board = relu(self.conv1.forward(boards) + context);
        let board = relu(self.conv2.forward(board));
        let board = relu(self.conv3.forward(board));

        let exchange = relu(self.exchange_hidden.forward(board.clone().flatten(1, 3)));
        let play_features = match &self.play_context {
            Some(layer) => {
                let context = layer
                    .forward(exchange.clone())
                    .reshape([count, CHANNELS, 1, 1]);
                relu(board + context)
            }
            None => board,
        };
        let play = self.play.forward(play_features).flatten(1, 3);
        Tensor::cat(vec![play, self.exchange.forward(exchange)], 1)
    }
}

fn sample_legal_action(
    architecture: Architecture,
    actions: &[Action],
    scores: &[f32],
    temperature: f64,
    rng: &mut impl Rng,
) -> Result<Action> {
    let candidates: Vec<_> = architecture
        .legal_choices(actions)
        .map(|(index, action)| (action, f64::from(scores[index])))
        .collect();
    if candidates.iter().any(|&(_, score)| !score.is_finite()) {
        return Err("DQN produced a non-finite score for a legal action".into());
    }

    let best = candidates
        .iter()
        .map(|&(_, score)| score)
        .fold(f64::NEG_INFINITY, f64::max);
    let weights = WeightedIndex::new(
        candidates
            .iter()
            .map(|&(_, score)| ((score - best) / temperature).exp()),
    )
    .map_err(|error| format!("could not sample a legal DQN action: {error}"))?;

    Ok(candidates[weights.sample(rng)].0)
}

pub struct GreedyPolicy<'a> {
    pub network: &'a Network,
    pub device: &'a Device,
}

impl Policy for GreedyPolicy<'_> {
    fn choose_action(&mut self, view: &PlayerView<'_>) -> Option<Action> {
        match view.legal_actions.as_slice() {
            [] => None,
            [Action::Pass] => Some(Action::Pass),
            _ => Some(
                self.network
                    .greedy_action(view, &self.network.observe(view), self.device),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use sequence_game::{Game, GameConfig, Player};

    use super::*;

    #[test]
    fn spatial_play_context_keeps_exchange_scores_and_round_trips() {
        let device = Device::flex();
        let spatial = SpatialNetwork::new(&device, false);
        let baseline = Network::Spatial(spatial.clone());
        let global = Network::Spatial(SpatialNetwork {
            play_context: Some(LinearConfig::new(HIDDEN, CHANNELS).init(&device)),
            ..spatial
        });
        let baseline_parameters = baseline.parameter_counts();
        let global_parameters = global.parameter_counts();
        assert_eq!(
            global_parameters.trainable_parameters - baseline_parameters.trainable_parameters,
            4_128,
        );
        assert_eq!(global_parameters.biases - baseline_parameters.biases, 32);

        let game = Game::new(GameConfig {
            shuffle_seed: 0,
            starting_player: Player::One,
            policies: Default::default(),
        });
        let observation = baseline.observe(&game.view(Player::One));
        let scores = |network: &Network| {
            network
                .action_scores(&observation, &device)
                .try_into_vec::<f32>()
                .unwrap()
        };
        let baseline_scores = scores(&baseline);
        let global_scores = scores(&global);
        let exchange_start = PLAY_PLANES * SQUARES;
        assert_ne!(
            baseline_scores[..exchange_start],
            global_scores[..exchange_start]
        );
        assert_eq!(
            baseline_scores[exchange_start..],
            global_scores[exchange_start..]
        );

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.bpk");
        std::fs::write(&path, &*global.checkpoint().unwrap()).unwrap();
        let loaded = Network::load(&path, &device).unwrap();
        assert_eq!(loaded.architecture(), Architecture::SpatialGlobal);
        assert_eq!(scores(&loaded), global_scores);
    }

    #[test]
    fn saved_history_models_score_public_plays_or_mask_them() {
        let device = Device::flex();
        let network = LegacyNetwork::new(&device, MoveHistory::Opponent);
        let mut game = Game::new(GameConfig {
            shuffle_seed: 0,
            starting_player: Player::One,
            policies: Default::default(),
        });
        let action = game.view(Player::One).legal_actions[0];
        game.apply(Player::One, action).unwrap();
        let view = game.view(Player::Two);
        let with_history = Observation::new(&view, true);
        let without_history = Observation::new(&view, false);
        let directory = tempfile::tempdir().unwrap();
        let scores = |network: &Network, observation| {
            network
                .action_scores(observation, &device)
                .try_into_vec::<f32>()
                .unwrap()
        };

        for mode in [MoveHistory::Opponent, MoveHistory::Zeroed] {
            let model = Network::Legacy(LegacyNetwork {
                move_history: mode,
                ..network.clone()
            });
            let path = directory.path().join("model.bpk");
            std::fs::write(&path, &*model.checkpoint().unwrap()).unwrap();
            let loaded = Network::load(&path, &device).unwrap();

            assert!(matches!(&loaded, Network::Legacy(model) if model.move_history == mode));
            assert_eq!(
                scores(&loaded, &with_history) == scores(&loaded, &without_history),
                mode == MoveHistory::Zeroed,
            );
        }
    }

    #[test]
    fn temperature_weights_only_legal_scores_and_stays_stable_at_low_temperature() {
        let game = Game::new(GameConfig {
            shuffle_seed: 0,
            starting_player: Player::One,
            policies: Default::default(),
        });
        let view = game.view(Player::One);
        let actions = &view.legal_actions[..2];
        let [best, other] = [actions[0], actions[1]];
        let architecture = Architecture::Legacy;
        let mut scores = [f32::MAX; LEGACY_ACTIONS];
        scores[architecture.action_index(best).unwrap()] = 1.0;
        scores[architecture.action_index(other).unwrap()] = 0.0;
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let selected =
            sample_legal_action(architecture, actions, &scores, f64::MIN_POSITIVE, &mut rng)
                .unwrap();
        assert_eq!(selected, best);

        let best_count = (0..1000)
            .filter(|_| {
                sample_legal_action(architecture, actions, &scores, 1.0, &mut rng).unwrap() == best
            })
            .count();
        assert!((680..780).contains(&best_count));
    }
}
