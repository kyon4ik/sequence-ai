use std::num::NonZeroUsize;

use sequence_game::{GameConfig, Player, Position};
use sequence_match::{Match, MatchEnd, Replay};
use serde_json::Value;

use super::*;

fn decode(moves: &[u8]) -> Option<Vec<(AppliedAction, bool)>> {
    let (words, remainder) = moves.as_chunks::<BYTES_PER_ACTION>();
    if !remainder.is_empty() {
        return None;
    }

    words
        .iter()
        .map(|&[kind, source]| {
            if source & 0x80 != 0 {
                return None;
            }
            let player = if source & 0x40 == 0 {
                Player::One
            } else {
                Player::Two
            };
            let code = usize::from(source & 0x3f);
            let card = Card::new(RANKS[code % RANKS.len()], *SUITS.get(code / RANKS.len())?);
            let action = match kind & 0x7f {
                EXCHANGE => Action::Exchange(card),
                PASS if code == 0 => Action::Pass,
                target @ 0..=99 => Action::Play {
                    card,
                    target: Position::new(usize::from(target / 10), usize::from(target % 10))?,
                },
                _ => return None,
            };
            Some((AppliedAction { player, action }, kind & 0x80 != 0))
        })
        .collect()
}

#[test]
fn move_format_v1_has_stable_bytes() {
    let history = [
        (
            AppliedAction {
                player: Player::One,
                action: Action::Play {
                    card: Card::new(Rank::Jack, Suit::Hearts),
                    target: Position::new(9, 8).unwrap(),
                },
            },
            false,
        ),
        (
            AppliedAction {
                player: Player::Two,
                action: Action::Exchange(Card::new(Rank::King, Suit::Spades)),
            },
            true,
        ),
        (
            AppliedAction {
                player: Player::Two,
                action: Action::Pass,
            },
            false,
        ),
    ];
    let bytes = [98, 36, 228, 115, 101, 64];
    assert_eq!(pack_moves(history.into_iter()), bytes);
    assert_eq!(decode(&bytes).unwrap(), history);
    assert!(decode(&bytes[..5]).is_none());
    assert!(decode(&[101, 0x80]).is_none());
    assert!(decode(&[102, 0]).is_none());
    assert!(decode(&[101, 1]).is_none());
    assert!(decode(&[100, 52]).is_none());
}

#[test]
fn archived_game_can_be_replayed_after_reopening_sqlite() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("games.sqlite3");
    let config = MatchConfig {
        game: GameConfig {
            shuffle_seed: u64::MAX,
            starting_player: Player::Two,
            policies: ["human".to_owned(), "heuristic".to_owned()],
        },
        policy_seeds: [Some(u64::MAX - 1), Some(47)],
        action_limit: NonZeroUsize::new(3).unwrap(),
    };
    let mut game = Match::new(config.clone(), true);
    while let Some(view) = game.active_view() {
        game.step(game.current_player().unwrap(), view.legal_actions[0])
            .unwrap();
    }
    assert_eq!(game.end(), Some(MatchEnd::ActionLimit));
    let actions = game.recorded_actions().unwrap();
    let moves = pack_moves(actions.iter().copied().map(|action| (action, false)));
    let time = UNIX_EPOCH + Duration::from_secs(100);
    let record = GameRecord {
        id: "game".to_owned(),
        opponent_id: "heuristic".to_owned(),
        human_seat: 0,
        started_at: time,
        ended_at: time + Duration::from_secs(1),
        end: EndReason::Finished(End::ActionLimit),
        config,
        policy: PolicyDetails::Heuristic,
        moves,
    };
    Archive::open(&path).unwrap().insert(&record).unwrap();

    let archive = Archive::open(&path).unwrap();
    let (opponent, starting_seat, reason, format, metadata, bytes): (
        String,
        i64,
        String,
        i64,
        String,
        Vec<u8>,
    ) = archive
        .0
        .query_row(
            "SELECT opponent_id, starting_seat, end_reason, moves_format, config_json, moves
             FROM games WHERE id = 'game'",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            },
        )
        .unwrap();
    assert_eq!(reason, "action_limit");
    assert_eq!(format, 1);
    assert_eq!(bytes.len(), 2 * actions.len());
    let metadata: Value = serde_json::from_str(&metadata).unwrap();
    let config = MatchConfig {
        game: GameConfig {
            shuffle_seed: metadata["shuffle_seed"].as_str().unwrap().parse().unwrap(),
            starting_player: [Player::One, Player::Two][starting_seat as usize],
            policies: ["human".to_owned(), opponent],
        },
        policy_seeds: std::array::from_fn(|seat| {
            metadata["policy_seeds"][seat]
                .as_str()
                .map(|seed| seed.parse().unwrap())
        }),
        action_limit: NonZeroUsize::new(metadata["action_limit"].as_u64().unwrap() as usize)
            .unwrap(),
    };
    assert_eq!(game.config(), &config);
    let replay = Replay {
        config,
        end: MatchEnd::ActionLimit,
        actions: decode(&bytes)
            .unwrap()
            .into_iter()
            .map(|(action, _)| action)
            .collect(),
    };
    assert_eq!(replay.actions, actions);
    let rebuilt = replay.play(|_, _| {}).unwrap();
    assert_eq!(rebuilt.end(), game.end());
}
