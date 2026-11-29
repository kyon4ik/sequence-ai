use sequence_game::{
    Action, BOARD_SIZE, Board, Card, Effect, PLAY_HISTORY_LENGTH, PlayerView, Position, Rank,
    Space, Suit,
};
use serde::{Deserialize, Serialize};

pub const BOARD_CHANNELS: usize = 5;
pub const SQUARES: usize = BOARD_SIZE * BOARD_SIZE;
const PLAYABLE_SQUARES: usize = SQUARES - CORNERS.len();
const CARDS: usize = 52;
const NON_JACK_RANKS: usize = 12;
const SUITS: usize = 4;
const CORNERS: [usize; 4] = [0, BOARD_SIZE - 1, SQUARES - BOARD_SIZE, SQUARES - 1];

pub const CONTEXT_FEATURES: usize = 3 * CARDS + 6;
pub const HISTORY_FEATURES: usize = PLAY_HISTORY_LENGTH * (CARDS + SQUARES);
pub const LEGACY_ACTIONS: usize = (1 + SUITS) * PLAYABLE_SQUARES + EXCHANGE_ACTIONS;
pub const SPATIAL_BOARD_CHANNELS: usize = 8;
pub const SPATIAL_CONTEXT_FEATURES: usize = 4;
pub const PLAY_PLANES: usize = 3;
pub const EXCHANGE_ACTIONS: usize = SUITS * NON_JACK_RANKS;
const SPATIAL_ACTIONS: usize = PLAY_PLANES * SQUARES + EXCHANGE_ACTIONS;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Architecture {
    #[default]
    Legacy,
    Spatial,
    SpatialGlobal,
}

impl Architecture {
    pub fn is_legacy(&self) -> bool {
        *self == Self::Legacy
    }

    pub fn action_count(self) -> usize {
        match self {
            Self::Legacy => LEGACY_ACTIONS,
            Self::Spatial | Self::SpatialGlobal => SPATIAL_ACTIONS,
        }
    }

    pub fn action_index(self, action: Action) -> Option<usize> {
        match self {
            Self::Legacy => legacy_action_index(action),
            Self::Spatial | Self::SpatialGlobal => spatial_action_index(action),
        }
    }

    pub fn legal_choices(self, actions: &[Action]) -> impl Iterator<Item = (usize, Action)> {
        let mut seen = [false; LEGACY_ACTIONS];
        actions.iter().filter_map(move |&action| {
            let index = self.action_index(action)?;
            (!std::mem::replace(&mut seen[index], true)).then_some((index, action))
        })
    }
}

fn legacy_action_index(action: Action) -> Option<usize> {
    match action {
        Action::Play { card, target } if !target.is_corner() => {
            let plane = if card.rank == Rank::Jack {
                1 + card.suit as usize
            } else {
                0
            };
            let square = square_index(target);
            let earlier_corners = CORNERS
                .into_iter()
                .filter(|&corner| corner < square)
                .count();
            Some(plane * PLAYABLE_SQUARES + square - earlier_corners)
        }
        Action::Exchange(card) if card.rank != Rank::Jack => {
            Some((1 + SUITS) * PLAYABLE_SQUARES + exchange_index(card))
        }
        _ => None,
    }
}

fn spatial_action_index(action: Action) -> Option<usize> {
    match action {
        Action::Play { card, target } if !target.is_corner() => {
            let plane = match card.effect() {
                Effect::Match => 0,
                Effect::Wild => 1,
                Effect::Remove => 2,
            };
            Some(plane * SQUARES + square_index(target))
        }
        Action::Exchange(card) if card.rank != Rank::Jack => {
            Some(PLAY_PLANES * SQUARES + exchange_index(card))
        }
        _ => None,
    }
}

fn exchange_index(card: Card) -> usize {
    card.suit as usize * NON_JACK_RANKS + card.rank as usize
}

fn square_index(position: Position) -> usize {
    position.row() * BOARD_SIZE + position.column()
}

const fn card_index(card: Card) -> usize {
    card.suit as usize * (NON_JACK_RANKS + 1) + card.rank as usize
}

fn card_counts(cards: &[Card]) -> [f32; CARDS] {
    let mut counts = [0.0; CARDS];
    for &card in cards {
        counts[card_index(card)] += 0.5;
    }
    counts
}

#[derive(Serialize, Deserialize)]
pub struct Observation {
    #[serde(with = "super::snapshot::array")]
    pub board: [f32; BOARD_CHANNELS * SQUARES],
    #[serde(with = "super::snapshot::array")]
    pub features: [f32; CONTEXT_FEATURES],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recent_plays: Option<[Option<(usize, usize)>; PLAY_HISTORY_LENGTH]>,
}

impl Observation {
    pub fn new(view: &PlayerView<'_>, include_history: bool) -> Self {
        let player = view.player;
        let own = player.index();
        let other = player.opponent().index();
        let hand = card_counts(view.hand);
        let mut planes = [[0.0; SQUARES]; BOARD_CHANNELS];

        for position in Position::all() {
            let square = square_index(position);
            match view.board.space(position) {
                Space::Corner => {
                    planes[0][square] = 1.0;
                    planes[1][square] = 1.0;
                }
                Space::Labeled { card, chip } => {
                    planes[0][square] = f32::from(chip == Some(player));
                    planes[1][square] = f32::from(chip == Some(player.opponent()));
                    planes[4][square] = hand[card_index(card)];
                }
            }
        }

        for (seat, plane) in [(own, 2), (other, 3)] {
            for sequence in view.claimed_sequences[seat] {
                for &position in sequence.spaces() {
                    if !position.is_corner() {
                        planes[plane][square_index(position)] = 1.0;
                    }
                }
            }
        }

        let mut features = [0.0; CONTEXT_FEATURES];
        features[..CARDS].copy_from_slice(&hand);
        features[CARDS..2 * CARDS].copy_from_slice(&card_counts(view.discard_piles[own]));
        features[2 * CARDS..3 * CARDS].copy_from_slice(&card_counts(view.discard_piles[other]));
        features[3 * CARDS..].copy_from_slice(&[
            view.claimed_sequences[own].len() as f32 / 2.0,
            view.claimed_sequences[other].len() as f32 / 2.0,
            view.hand_sizes[other] as f32 / 7.0,
            view.draw_pile_size as f32 / 104.0,
            f32::from(view.consecutive_passes) / 3.0,
            f32::from(
                view.legal_actions
                    .iter()
                    .any(|action| matches!(action, Action::Exchange(_))),
            ),
        ]);

        Self {
            board: std::array::from_fn(|index| planes[index / SQUARES][index % SQUARES]),
            features,
            recent_plays: include_history.then(|| {
                view.opponent_plays
                    .map(|play| play.map(|play| (card_index(play.card), square_index(play.target))))
            }),
        }
    }

    pub fn write_history(&self, features: &mut [f32]) {
        if let Some(plays) = &self.recent_plays {
            let (slots, _) = features.as_chunks_mut::<{ CARDS + SQUARES }>();
            for (slot, play) in slots.iter_mut().zip(plays) {
                if let Some((card, target)) = *play {
                    slot[card] = 1.0;
                    slot[CARDS + target] = 1.0;
                }
            }
        }
    }

    pub fn write_spatial_board(&self, board: &mut Vec<f32>) {
        const JACKS: [Card; SUITS] = [
            Card::new(Rank::Jack, Suit::Clubs),
            Card::new(Rank::Jack, Suit::Diamonds),
            Card::new(Rank::Jack, Suit::Hearts),
            Card::new(Rank::Jack, Suit::Spades),
        ];
        let mut wild = 0.0;
        let mut removal = 0.0;
        for jack in JACKS {
            let count = self.features[card_index(jack)] / 2.0;
            match jack.effect() {
                Effect::Wild => wild += count,
                Effect::Remove => removal += count,
                Effect::Match => unreachable!("a Jack has a special effect"),
            }
        }
        let mut wild_jacks = [0.0; SQUARES];
        let mut removal_jacks = [0.0; SQUARES];
        let mut discards = [0.0; SQUARES];

        let discarded = |card| {
            let index = card_index(card);
            self.features[CARDS + index] + self.features[2 * CARDS + index]
        };
        for position in Position::all() {
            let square = square_index(position);
            if let Some(card) = Board::label(position) {
                let own = self.board[square];
                let opponent = self.board[SQUARES + square];
                let opponent_protected = self.board[3 * SQUARES + square];
                wild_jacks[square] = wild * (1.0 - own - opponent);
                removal_jacks[square] = removal * (opponent - opponent_protected);
                discards[square] = discarded(card);
            }
        }
        // Jacks have no printed squares. Store their discards in suit order at the corners.
        for (square, card) in CORNERS.into_iter().zip(JACKS) {
            discards[square] = discarded(card);
        }

        board.extend_from_slice(&self.board);
        board.extend(wild_jacks);
        board.extend(removal_jacks);
        board.extend(discards);
    }

    pub fn spatial_features(&self) -> [f32; SPATIAL_CONTEXT_FEATURES] {
        let [own, opponent, _, _, passes, exchange] = self.features[3 * CARDS..] else {
            unreachable!("base observation contains six game features");
        };
        [own, opponent, passes, exchange]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use sequence_game::{Game, GameConfig, Player};

    use super::*;

    #[test]
    fn each_action_has_its_own_output_and_pass_has_none() {
        let game = Game::new(GameConfig {
            shuffle_seed: 0,
            starting_player: Player::One,
            policies: Default::default(),
        });
        let view = game.view(Player::One);
        let mut indices = HashSet::new();

        for target in Position::all() {
            let Space::Labeled { card, .. } = view.board.space(target) else {
                continue;
            };
            for card in
                std::iter::once(card).chain(Card::all().filter(|card| card.rank == Rank::Jack))
            {
                assert!(
                    indices.insert(legacy_action_index(Action::Play { card, target }).unwrap())
                );
            }
        }
        for card in Card::all().filter(|card| card.rank != Rank::Jack) {
            assert!(indices.insert(legacy_action_index(Action::Exchange(card)).unwrap()));
        }

        assert_eq!(LEGACY_ACTIONS, 528);
        assert_eq!(indices, (0..528).collect());
        assert_eq!(legacy_action_index(Action::Pass), None);
    }

    #[test]
    fn spatial_planes_encode_jack_targets_and_both_discard_piles() {
        let mut game = Game::new(GameConfig {
            shuffle_seed: 0,
            starting_player: Player::One,
            policies: Default::default(),
        });
        let first_play = game
            .view(Player::One)
            .legal_actions
            .into_iter()
            .find(|action| matches!(action, Action::Play { card, .. } if card.rank != Rank::Jack))
            .unwrap();
        let Action::Play { card, target } = first_play else {
            unreachable!();
        };
        game.apply(Player::One, first_play).unwrap();

        let wild = Card::new(Rank::Jack, Suit::Clubs);
        let other_wild = Card::new(Rank::Jack, Suit::Diamonds);
        let removal = Card::new(Rank::Jack, Suit::Hearts);
        let discarded = Card::all().find(|&candidate| candidate != card).unwrap();
        let hand = [card, wild, wild, other_wild, removal];
        let other_discards = [card, discarded];
        let own_discards = [discarded, other_wild];
        let mut view = game.view(Player::Two);
        view.hand = &hand;
        view.discard_piles = [&other_discards, &own_discards];
        view.consecutive_passes = 2;
        view.legal_actions.push(Action::Exchange(card));
        let mut observation = Observation::new(&view, false);
        let mut board = Vec::new();
        observation.write_spatial_board(&mut board);

        assert_eq!(observation.spatial_features(), [0.0, 0.0, 2.0 / 3.0, 1.0]);
        let (planes, remainder) = board.as_chunks::<SQUARES>();
        assert_eq!(planes.len(), SPATIAL_BOARD_CHANNELS);
        assert!(remainder.is_empty());
        let occupied = square_index(target);
        let empty = Position::all()
            .find(|&position| position != target && Board::label(position) == Some(card))
            .map(square_index)
            .unwrap();
        assert_eq!(planes[4][occupied], 0.5);
        assert_eq!(planes[5][empty], 0.75);
        assert_eq!(planes[5][occupied], 0.0);
        assert_eq!(planes[6][empty], 0.0);
        assert_eq!(planes[6][occupied], 0.25);
        assert_eq!(planes[7][empty], 0.5);
        assert_eq!(planes[7][occupied], 0.5);
        assert_eq!(
            CORNERS.map(|corner| planes[7][corner]),
            [0.0, 0.5, 0.0, 0.0]
        );
        for position in
            Position::all().filter(|&position| Board::label(position) == Some(discarded))
        {
            assert_eq!(planes[7][square_index(position)], 1.0);
        }

        observation.board[3 * SQUARES + occupied] = 1.0;
        board.clear();
        observation.write_spatial_board(&mut board);
        assert_eq!(board[6 * SQUARES + occupied], 0.0);
    }

    #[test]
    fn spatial_actions_use_row_major_planes_and_group_jacks_by_effect() {
        let target = Position::new(2, 3).unwrap();
        let play = |card| Action::Play { card, target };
        let card = Board::label(target).unwrap();
        let wild = play(Card::new(Rank::Jack, Suit::Clubs));
        let other_wild = play(Card::new(Rank::Jack, Suit::Diamonds));
        let removal = play(Card::new(Rank::Jack, Suit::Hearts));
        let other_removal = play(Card::new(Rank::Jack, Suit::Spades));
        let architecture = Architecture::Spatial;
        let actions = [
            play(card),
            wild,
            other_wild,
            removal,
            other_removal,
            Action::Exchange(card),
        ];

        assert_eq!(architecture.action_count(), 348);
        assert_eq!(architecture.action_index(Action::Pass), None);
        assert_eq!(
            architecture.action_index(Action::Play {
                card: Card::new(Rank::Jack, Suit::Clubs),
                target: Position::new(0, 0).unwrap(),
            }),
            None
        );
        assert_eq!(
            architecture.legal_choices(&actions).collect::<Vec<_>>(),
            [
                (23, play(card)),
                (123, wild),
                (223, removal),
                (319, Action::Exchange(card))
            ]
        );
    }
}
