use std::{
    collections::{HashMap, hash_map::Entry},
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
};

use sequence_game::{Action, BOARD_SIZE, GameConfig, Outcome, Player, Position, Space};
use sequence_match::{AppliedAction, Match, MatchConfig, MatchEnd};
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;

use crate::agents::{MatchPolicy, Registry};

#[derive(Debug)]
pub enum Error {
    UnknownOpponent,
    InvalidSeat,
    NotFound,
    StaleRevision,
    Finished,
    IllegalAction,
    Capacity,
    Internal,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Create {
    opponent: String,
    #[serde(default)]
    human_seat: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Submit {
    revision: usize,
    action: WireAction,
}

#[derive(Serialize)]
pub struct Created {
    token: String,
    #[serde(rename = "match")]
    snapshot: Snapshot,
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
    #[serde(flatten)]
    action: WireAction,
}

impl From<AppliedAction> for RecordedAction {
    fn from(applied: AppliedAction) -> Self {
        Self {
            player: applied.player.index(),
            action: applied.action.into(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum End {
    Win { winner: usize },
    Draw,
    ActionLimit,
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
    revision: usize,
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

#[derive(Clone)]
struct Session<'a> {
    game: Match,
    human: Player,
    policy: Box<dyn MatchPolicy + 'a>,
}

impl Session<'_> {
    fn run_ai(&mut self) -> Result<(), Error> {
        while self.game.current_player() == Some(self.human.opponent()) {
            match catch_unwind(AssertUnwindSafe(|| {
                self.game.step_policy(&mut *self.policy)
            })) {
                Ok(Ok(_)) => {}
                Ok(Err(error)) => {
                    eprintln!("AI action failed: {error}");
                    return Err(Error::Internal);
                }
                Err(_) => return Err(Error::Internal),
            }
        }
        Ok(())
    }

    fn submit(&mut self, request: Submit) -> Result<(), Error> {
        if request.revision != self.game.action_count() {
            return Err(Error::StaleRevision);
        }
        if self.game.end().is_some() {
            return Err(Error::Finished);
        }
        let view = self.game.game().view(self.human);
        let action = view
            .legal_actions
            .into_iter()
            .find(|&action| WireAction::from(action) == request.action)
            .ok_or(Error::IllegalAction)?;

        // A failed AI reply leaves both the rules state and the policy RNG unchanged.
        let mut next = self.clone();
        next.game
            .step(self.human, action)
            .map_err(|_| Error::Internal)?;
        next.run_ai()?;
        *self = next;
        Ok(())
    }

    fn snapshot(&self, id: &str) -> Snapshot {
        let view = self.game.game().view(self.human);
        let current_player = self.game.current_player();
        let (board, chips) = Position::all()
            .map(|position| match view.board.space(position) {
                Space::Corner => (None, None),
                Space::Labeled { card, chip } => (Some(card.to_string()), chip.map(Player::index)),
            })
            .unzip();

        Snapshot {
            id: id.to_owned(),
            opponent: self.game.config().game.policies[self.human.opponent().index()].clone(),
            human_seat: self.human.index(),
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
            outcome: self.game.end().map(Into::into),
            hand: view.hand.iter().map(ToString::to_string).collect(),
            legal_actions: if current_player == Some(self.human) {
                view.legal_actions.into_iter().map(Into::into).collect()
            } else {
                Vec::new()
            },
            actions: self
                .game
                .recorded_actions()
                .expect("interactive matches record their actions")
                .iter()
                .copied()
                .map(Into::into)
                .collect(),
        }
    }
}

fn cell_index(position: Position) -> usize {
    position.row() * BOARD_SIZE + position.column()
}

struct MatchEntry<'a> {
    token: String,
    session: Mutex<Option<Session<'a>>>,
}

pub struct Matches<'a> {
    entries: Mutex<HashMap<String, Arc<MatchEntry<'a>>>>,
    capacity: usize,
    action_limit: NonZeroUsize,
}

impl<'a> Matches<'a> {
    pub fn new(capacity: NonZeroUsize, action_limit: NonZeroUsize) -> Self {
        Self {
            entries: Mutex::default(),
            capacity: capacity.get(),
            action_limit,
        }
    }

    pub fn create(&self, agents: &Registry<'a>, request: Create) -> Result<Created, Error> {
        let human = match request.human_seat {
            0 => Player::One,
            1 => Player::Two,
            _ => return Err(Error::InvalidSeat),
        };
        if self.entries.lock().expect("match registry").len() >= self.capacity {
            return Err(Error::Capacity);
        }

        let shuffle_seed = u64::from_ne_bytes(random_bytes()?);
        let policy_seed = u64::from_ne_bytes(random_bytes()?);
        let policy = agents
            .build(&request.opponent, policy_seed)
            .ok_or(Error::UnknownOpponent)?;
        let mut policies = ["human".to_owned(), "human".to_owned()];
        policies[human.opponent().index()] = request.opponent;
        let mut policy_seeds = [None; 2];
        policy_seeds[human.opponent().index()] = Some(policy_seed);
        let game = Match::new(
            MatchConfig {
                game: GameConfig {
                    shuffle_seed,
                    starting_player: Player::One,
                    policies,
                },
                policy_seeds,
                action_limit: self.action_limit,
            },
            true,
        );

        let mut session = Session {
            game,
            human,
            policy,
        };
        session.run_ai()?;
        let token = hex::encode(random_bytes::<32>()?);
        let snapshot = loop {
            let id = hex::encode(random_bytes::<16>()?);
            let snapshot = session.snapshot(&id);
            let mut entries = self.entries.lock().expect("match registry");
            if entries.len() >= self.capacity {
                return Err(Error::Capacity);
            }
            if let Entry::Vacant(slot) = entries.entry(id) {
                slot.insert(Arc::new(MatchEntry {
                    token: token.clone(),
                    session: Mutex::new(Some(session)),
                }));
                break snapshot;
            }
        };

        Ok(Created { token, snapshot })
    }

    fn entry(&self, id: &str, token: &str) -> Result<Arc<MatchEntry<'a>>, Error> {
        let entries = self.entries.lock().expect("match registry");
        let entry = entries.get(id).ok_or(Error::NotFound)?;
        if !bool::from(entry.token.as_bytes().ct_eq(token.as_bytes())) {
            return Err(Error::NotFound);
        }
        Ok(Arc::clone(entry))
    }

    pub fn get(&self, id: &str, token: &str) -> Result<Snapshot, Error> {
        let entry = self.entry(id, token)?;
        let guard = entry.session.lock().expect("match session");
        let session = guard.as_ref().ok_or(Error::NotFound)?;
        Ok(session.snapshot(id))
    }

    pub fn submit(&self, id: &str, token: &str, request: Submit) -> Result<Snapshot, Error> {
        let entry = self.entry(id, token)?;
        let mut guard = entry.session.lock().expect("match session");
        let session = guard.as_mut().ok_or(Error::NotFound)?;
        session.submit(request)?;
        Ok(session.snapshot(id))
    }

    pub fn delete(&self, id: &str, token: &str) -> Result<(), Error> {
        let entry = self.entry(id, token)?;
        let mut guard = entry.session.lock().expect("match session");
        guard.take().ok_or(Error::NotFound)?;
        self.entries.lock().expect("match registry").remove(id);
        Ok(())
    }
}

fn random_bytes<const N: usize>() -> Result<[u8; N], Error> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|error| {
        eprintln!("could not get match randomness: {error}");
        Error::Internal
    })?;
    Ok(bytes)
}

#[cfg(test)]
mod tests;
