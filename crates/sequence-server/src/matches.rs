use std::{
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
    time::{Duration, Instant},
};

use sequence_agents::RandomAgent;
use sequence_game::{Action, BOARD_SIZE, GameConfig, Outcome, Player, Position, Space};
use sequence_match::{AppliedAction, Match, MatchConfig, MatchEnd};
use serde::{Deserialize, Serialize};

use crate::agents::{MatchPolicy, Registry};

#[derive(Debug)]
pub enum Error {
    UnknownOpponent,
    InvalidSeat,
    NotFound,
    StaleRevision,
    Finished,
    IllegalAction,
    QueueFull,
    Busy,
    Waiting,
    AiTurn,
    TurnExpired,
    Internal,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Create {
    pub opponent: String,
    #[serde(default)]
    pub human_seat: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Submit {
    pub revision: usize,
    action: WireAction,
}

#[derive(Serialize)]
pub struct Created {
    pub token: String,
    #[serde(rename = "match")]
    pub snapshot: StateView,
}

#[derive(Serialize)]
pub struct StateView {
    #[serde(flatten)]
    pub snapshot: Arc<Snapshot>,
    pub turn_remaining_ms: Option<u64>,
}

#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum WireAction {
    Play { card: String, target: usize },
    Exchange { card: String },
    Pass {},
}

impl From<Action> for WireAction {
    fn from(action: Action) -> Self {
        match action {
            Action::Play { card, target } => Self::Play {
                card: card.to_string(),
                target: cell_index(target),
            },
            Action::Exchange(card) => Self::Exchange {
                card: card.to_string(),
            },
            Action::Pass => Self::Pass {},
        }
    }
}

#[derive(Serialize)]
struct RecordedAction {
    player: usize,
    timed_out: bool,
    #[serde(flatten)]
    action: WireAction,
}

impl RecordedAction {
    fn new(applied: AppliedAction, timed_out: bool) -> Self {
        Self {
            player: applied.player.index(),
            timed_out,
            action: applied.action.into(),
        }
    }
}

#[derive(Clone, Copy, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum End {
    Win { winner: usize },
    Draw,
    ActionLimit,
    ServerError,
}

impl From<MatchEnd> for End {
    fn from(end: MatchEnd) -> Self {
        match end {
            MatchEnd::Completed(Outcome::Win(winner)) => Self::Win {
                winner: winner.index(),
            },
            MatchEnd::Completed(Outcome::Draw) => Self::Draw,
            MatchEnd::ActionLimit => Self::ActionLimit,
        }
    }
}

#[derive(Serialize)]
pub struct Snapshot {
    id: String,
    opponent: String,
    human_seat: usize,
    pub revision: usize,
    board: Vec<Option<String>>,
    chips: Vec<Option<usize>>,
    sequences: [Vec<Vec<usize>>; 2],
    discard_piles: [Vec<String>; 2],
    hand_sizes: [usize; 2],
    draw_pile_size: usize,
    current_player: Option<usize>,
    consecutive_passes: u8,
    exchanged_this_turn: bool,
    outcome: Option<End>,
    hand: Vec<String>,
    legal_actions: Vec<WireAction>,
    actions: Vec<RecordedAction>,
}

pub const TURN_TIME: Duration = Duration::from_secs(30);

pub struct Session<'a> {
    game: Match,
    human: Player,
    policy: Option<Box<dyn MatchPolicy + 'a>>,
    random: RandomAgent,
    timed_out: Vec<usize>,
    pub deadline: Option<Instant>,
    failed: bool,
}

impl<'a> Session<'a> {
    pub fn new(
        agents: &Registry<'a>,
        request: &Create,
        action_limit: NonZeroUsize,
        now: Instant,
    ) -> Result<Self, Error> {
        let human = match request.human_seat {
            0 => Player::One,
            1 => Player::Two,
            _ => return Err(Error::InvalidSeat),
        };
        let shuffle_seed = u64::from_ne_bytes(random_bytes()?);
        let policy_seed = u64::from_ne_bytes(random_bytes()?);
        let timeout_seed = u64::from_ne_bytes(random_bytes()?);
        let policy = agents
            .build(&request.opponent, policy_seed)
            .ok_or(Error::UnknownOpponent)?;

        let mut policies = ["human".to_owned(), "human".to_owned()];
        policies[human.opponent().index()] = request.opponent.clone();
        let mut policy_seeds = [None; 2];
        policy_seeds[human.index()] = Some(timeout_seed);
        policy_seeds[human.opponent().index()] = Some(policy_seed);
        let game = Match::new(
            MatchConfig {
                game: GameConfig {
                    shuffle_seed,
                    starting_player: Player::One,
                    policies,
                },
                policy_seeds,
                action_limit,
            },
            true,
        );

        let mut session = Self {
            game,
            human,
            policy: Some(policy),
            random: RandomAgent::new(timeout_seed),
            timed_out: Vec::new(),
            deadline: None,
            failed: false,
        };
        session.update_clock(now);
        Ok(session)
    }

    pub fn revision(&self) -> usize {
        self.game.action_count()
    }

    pub fn config(&self) -> &MatchConfig {
        self.game.config()
    }

    pub fn human_seat(&self) -> usize {
        self.human.index()
    }

    pub fn opponent(&self) -> &str {
        &self.config().game.policies[self.human.opponent().index()]
    }

    pub fn history(&self) -> impl Iterator<Item = (AppliedAction, bool)> {
        self.game
            .recorded_actions()
            .expect("interactive matches record their actions")
            .iter()
            .copied()
            .enumerate()
            .map(|(index, action)| (action, self.timed_out.binary_search(&index).is_ok()))
    }

    pub fn outcome(&self) -> Option<End> {
        if self.failed {
            Some(End::ServerError)
        } else {
            self.game.end().map(Into::into)
        }
    }

    pub fn finished(&self) -> bool {
        self.outcome().is_some()
    }

    pub fn submit(&mut self, request: Submit, now: Instant) -> Result<(), Error> {
        if request.revision != self.revision() {
            return Err(Error::StaleRevision);
        }
        if self.finished() {
            return Err(Error::Finished);
        }
        let deadline = self.deadline.ok_or(Error::AiTurn)?;
        if now >= deadline {
            return Err(Error::TurnExpired);
        }
        let action = self
            .game
            .game()
            .view(self.human)
            .legal_actions
            .into_iter()
            .find(|&action| WireAction::from(action) == request.action)
            .ok_or(Error::IllegalAction)?;

        self.game
            .step(self.human, action)
            .map_err(|_| Error::Internal)?;
        self.update_clock(now);
        Ok(())
    }

    pub fn expire_turn(&mut self, now: Instant) {
        while self.game.current_player() == Some(self.human) {
            let revision = self.revision();
            if self.game.step_policy(&mut self.random).is_err() {
                self.failed = true;
                break;
            }
            self.timed_out.push(revision);
        }
        self.update_clock(now);
    }

    fn update_clock(&mut self, now: Instant) {
        if !self.finished() && self.game.current_player() == Some(self.human) {
            self.deadline.get_or_insert(now + TURN_TIME);
        } else {
            self.deadline = None;
        }
    }

    pub fn needs_ai(&self) -> bool {
        !self.finished() && self.deadline.is_none() && self.policy.is_some()
    }

    pub fn ai_job(&mut self, id: String) -> AiJob<'a> {
        AiJob {
            id,
            revision: self.revision(),
            game: self.game.clone(),
            policy: self.policy.take().expect("AI turn has an available policy"),
            opponent: self.human.opponent(),
        }
    }

    pub fn complete_ai(&mut self, result: AiResult<'a>, now: Instant) {
        if result.succeeded {
            self.game = result.job.game;
            self.policy = Some(result.job.policy);
        } else {
            self.failed = true;
        }
        self.update_clock(now);
    }

    pub fn snapshot(&self, id: &str) -> Snapshot {
        let view = self.game.game().view(self.human);
        let current_player = if self.failed {
            None
        } else {
            self.game.current_player()
        };
        let (board, chips) = Position::all()
            .map(|position| match view.board.space(position) {
                Space::Corner => (None, None),
                Space::Labeled { card, chip } => (Some(card.to_string()), chip.map(Player::index)),
            })
            .unzip();

        Snapshot {
            id: id.to_owned(),
            opponent: self.opponent().to_owned(),
            human_seat: self.human_seat(),
            revision: self.game.action_count(),
            board,
            chips,
            sequences: view.claimed_sequences.map(|sequences| {
                sequences
                    .iter()
                    .map(|sequence| sequence.spaces().iter().copied().map(cell_index).collect())
                    .collect()
            }),
            discard_piles: view
                .discard_piles
                .map(|cards| cards.iter().map(ToString::to_string).collect()),
            hand_sizes: view.hand_sizes,
            draw_pile_size: view.draw_pile_size,
            current_player: current_player.map(Player::index),
            consecutive_passes: view.consecutive_passes,
            exchanged_this_turn: view.exchanged_this_turn,
            outcome: self.outcome(),
            hand: view.hand.iter().map(ToString::to_string).collect(),
            legal_actions: if current_player == Some(self.human) {
                view.legal_actions.into_iter().map(Into::into).collect()
            } else {
                Vec::new()
            },
            actions: self
                .history()
                .map(|(action, timed_out)| RecordedAction::new(action, timed_out))
                .collect(),
        }
    }
}

fn cell_index(position: Position) -> usize {
    position.row() * BOARD_SIZE + position.column()
}

pub struct AiJob<'a> {
    pub id: String,
    pub revision: usize,
    game: Match,
    policy: Box<dyn MatchPolicy + 'a>,
    opponent: Player,
}

pub struct AiResult<'a> {
    pub job: AiJob<'a>,
    succeeded: bool,
}

impl<'a> AiJob<'a> {
    pub fn run(mut self) -> AiResult<'a> {
        let result = catch_unwind(AssertUnwindSafe(|| {
            while self.game.current_player() == Some(self.opponent) {
                self.game.step_policy(&mut *self.policy)?;
            }
            Ok::<_, sequence_match::MatchError>(())
        }));
        let succeeded = matches!(result, Ok(Ok(())));
        if !succeeded {
            tracing::error!(match_id = %self.id, revision = self.revision, panicked = result.is_err(), "AI turn failed");
        }

        AiResult {
            job: self,
            succeeded,
        }
    }
}

pub fn random_bytes<const N: usize>() -> Result<[u8; N], Error> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|error| {
        tracing::error!(%error, "could not get match randomness");
        Error::Internal
    })?;
    Ok(bytes)
}

#[cfg(test)]
mod tests;
