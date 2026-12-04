use std::{
    path::Path,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use rusqlite::{Connection, TransactionBehavior, params};
use sequence_game::{Action, BOARD_SIZE, Card, Rank, Suit};
use sequence_match::{AppliedAction, MatchConfig};
use serde::Serialize;
use tokio::sync::mpsc;

use crate::{Result, agents::PolicyDetails, matches::End};

pub const QUEUE_CAPACITY: usize = 128;
const BUSY_TIMEOUT: Duration = Duration::from_secs(1);
const SCHEMA_VERSION: i64 = 1;
const MOVES_FORMAT: i64 = 1;
const BYTES_PER_ACTION: usize = 2;

const SCHEMA: &str = "
    CREATE TABLE games (
        id TEXT PRIMARY KEY,
        opponent_id TEXT NOT NULL,
        human_seat INTEGER NOT NULL CHECK (human_seat IN (0, 1)),
        starting_seat INTEGER NOT NULL CHECK (starting_seat IN (0, 1)),
        started_at_ms INTEGER NOT NULL,
        ended_at_ms INTEGER NOT NULL,
        end_reason TEXT NOT NULL,
        winner_seat INTEGER CHECK (winner_seat IN (0, 1)),
        action_count INTEGER NOT NULL CHECK (action_count >= 0),
        config_json TEXT NOT NULL,
        moves_format INTEGER NOT NULL,
        moves BLOB NOT NULL,
        CHECK ((end_reason = 'win') = (winner_seat IS NOT NULL)),
        CHECK (moves_format <> 1 OR length(moves) = 2 * action_count)
    ) STRICT;
";

const INSERT_GAME: &str = "
    INSERT INTO games (
        id, opponent_id, human_seat, starting_seat, started_at_ms, ended_at_ms,
        end_reason, winner_seat, action_count, config_json, moves_format, moves
    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
";

#[derive(Clone, Copy)]
pub enum EndReason {
    Finished(End),
    Quit,
    Inactive,
}

impl EndReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::Finished(End::Win { .. }) => "win",
            Self::Finished(End::Draw) => "draw",
            Self::Finished(End::ActionLimit) => "action_limit",
            Self::Finished(End::ServerError) => "server_error",
            Self::Quit => "quit",
            Self::Inactive => "inactive",
        }
    }

    pub fn winner(self) -> Option<usize> {
        match self {
            Self::Finished(End::Win { winner }) => Some(winner),
            _ => None,
        }
    }
}

pub struct GameRecord {
    pub id: String,
    pub opponent_id: String,
    pub human_seat: usize,
    pub started_at: SystemTime,
    pub ended_at: SystemTime,
    pub end: EndReason,
    pub config: MatchConfig,
    pub policy: PolicyDetails,
    pub moves: Vec<u8>,
}

#[derive(Serialize)]
struct ReplayConfig<'a> {
    shuffle_seed: String,
    policy_seeds: [Option<String>; 2],
    action_limit: usize,
    policy: &'a PolicyDetails,
}

pub struct Archive(Connection);

impl Archive {
    pub fn open(path: &Path) -> Result<Self> {
        let mut db = Connection::open(path)?;
        db.busy_timeout(BUSY_TIMEOUT)?;

        let migration = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let version =
            migration.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))?;
        match version {
            0 => {
                migration.execute_batch(SCHEMA)?;
                migration.pragma_update(None, "user_version", SCHEMA_VERSION)?;
            }
            SCHEMA_VERSION => {}
            _ => return Err(format!("unsupported game archive schema version {version}").into()),
        }
        migration.prepare(INSERT_GAME)?;
        migration.commit()?;

        let mode: String = db.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
        if mode != "wal" {
            return Err(format!("SQLite could not enable WAL mode (got {mode})").into());
        }
        db.pragma_update(None, "synchronous", "FULL")?;
        Ok(Self(db))
    }

    pub fn run(self, mut queue: mpsc::Receiver<GameRecord>) {
        while let Some(game) = queue.blocking_recv() {
            if let Err(error) = self.insert(&game) {
                tracing::error!(match_id = %game.id, %error, "could not save game");
            }
        }
    }

    fn insert(&self, game: &GameRecord) -> Result<()> {
        let config_json = serde_json::to_string(&ReplayConfig {
            shuffle_seed: game.config.game.shuffle_seed.to_string(),
            policy_seeds: game
                .config
                .policy_seeds
                .map(|seed| seed.map(|seed| seed.to_string())),
            action_limit: game.config.action_limit.get(),
            policy: &game.policy,
        })?;

        self.0.prepare_cached(INSERT_GAME)?.execute(params![
            game.id,
            game.opponent_id,
            game.human_seat as i64,
            game.config.game.starting_player.index() as i64,
            unix_millis(game.started_at),
            unix_millis(game.ended_at),
            game.end.label(),
            game.end.winner().map(|seat| seat as i64),
            (game.moves.len() / BYTES_PER_ACTION) as i64,
            config_json,
            MOVES_FORMAT,
            game.moves,
        ])?;
        Ok(())
    }
}

fn unix_millis(time: SystemTime) -> i64 {
    time.duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

const EXCHANGE: u8 = 100;
const PASS: u8 = 101;
const _: () = assert!(BOARD_SIZE * BOARD_SIZE == EXCHANGE as usize);
const SUITS: [Suit; 4] = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
const RANKS: [Rank; 13] = [
    Rank::Ace,
    Rank::Two,
    Rank::Three,
    Rank::Four,
    Rank::Five,
    Rank::Six,
    Rank::Seven,
    Rank::Eight,
    Rank::Nine,
    Rank::Ten,
    Rank::Jack,
    Rank::Queen,
    Rank::King,
];

pub fn pack_moves(history: impl Iterator<Item = (AppliedAction, bool)>) -> Vec<u8> {
    history
        .flat_map(|(applied, timed_out)| {
            let (kind, card) = match applied.action {
                Action::Play { card, target } => (
                    (target.row() * BOARD_SIZE + target.column()) as u8,
                    card_id(card),
                ),
                Action::Exchange(card) => (EXCHANGE, card_id(card)),
                Action::Pass => (PASS, 0),
            };
            // Version 1 uses the high bit of the first byte for timeouts and bit 6 of
            // the second byte for the seat. Card codes are fixed by SUITS and RANKS.
            [
                kind | (u8::from(timed_out) << 7),
                card | ((applied.player.index() as u8) << 6),
            ]
        })
        .collect()
}

fn card_id(card: Card) -> u8 {
    let suit = SUITS
        .iter()
        .position(|&suit| suit == card.suit)
        .expect("archived suit");
    let rank = RANKS
        .iter()
        .position(|&rank| rank == card.rank)
        .expect("archived rank");
    (suit * RANKS.len() + rank) as u8
}

#[cfg(test)]
mod tests;
