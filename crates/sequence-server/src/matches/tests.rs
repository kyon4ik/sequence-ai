use sequence_agents::{HeuristicAgent, Policy};
use sequence_game::PlayerView;

use super::*;

fn game(seed: u64, action_limit: usize) -> Match {
    Match::new(
        MatchConfig {
            game: GameConfig {
                shuffle_seed: seed,
                starting_player: Player::One,
                policies: ["human".into(), "test".into()],
            },
            policy_seeds: [None, Some(seed)],
            action_limit: NonZeroUsize::new(action_limit).unwrap(),
        },
        true,
    )
}

#[derive(Clone)]
struct FailsOnce(bool);

impl Policy for FailsOnce {
    fn choose_action(&mut self, view: &PlayerView<'_>) -> Option<Action> {
        if std::mem::replace(&mut self.0, false) {
            None
        } else {
            view.legal_actions.first().copied()
        }
    }
}

#[test]
fn failed_reply_rolls_back_game_and_policy() {
    let mut session = Session {
        game: game(42, 512),
        human: Player::One,
        policy: Box::new(FailsOnce(true)),
    };
    let initial = serde_json::to_value(session.snapshot("test")).unwrap();

    for _ in 0..2 {
        let action = session.game.active_view().unwrap().legal_actions[0];
        assert!(matches!(
            session.submit(Submit {
                revision: 0,
                action: action.into(),
            }),
            Err(Error::Internal)
        ));
        assert_eq!(
            serde_json::to_value(session.snapshot("test")).unwrap(),
            initial
        );
    }
}

#[derive(Clone)]
struct AvoidSequences;

impl Policy for AvoidSequences {
    fn choose_action(&mut self, view: &PlayerView<'_>) -> Option<Action> {
        view.legal_actions
            .iter()
            .copied()
            .min_by_key(|&action| match action {
                Action::Play { card, .. } => {
                    let preview = view.preview_play(action).unwrap();
                    (
                        preview.wins,
                        preview.new_claims.len(),
                        card.effect() == sequence_game::Effect::Remove,
                    )
                }
                _ => (false, 0, false),
            })
    }
}

#[test]
fn turn_processing_handles_exchanges_passes_and_rule_outcomes() {
    let mut human_exchange = false;
    let mut ai_exchange = false;
    let mut human_pass = false;
    let mut ai_pass = false;

    for (seed, policy) in [
        (0, Box::new(HeuristicAgent::new(0)) as Box<dyn MatchPolicy>),
        (7, Box::new(AvoidSequences)),
    ] {
        let mut session = Session {
            game: game(seed, 512),
            human: Player::One,
            policy,
        };
        while let Some(view) = session.game.active_view() {
            assert_eq!(view.player, Player::One);
            let action = if seed == 7 {
                AvoidSequences.choose_action(&view).unwrap()
            } else {
                view.legal_actions[0]
            };
            let revision = session.game.action_count();
            session
                .submit(Submit {
                    revision,
                    action: action.into(),
                })
                .unwrap();
            let applied = &session.game.recorded_actions().unwrap()[revision..];
            assert_eq!(
                applied[0],
                AppliedAction {
                    player: Player::One,
                    action
                }
            );

            match action {
                Action::Exchange(_) => {
                    human_exchange = true;
                    assert_eq!(applied.len(), 1);
                    assert_eq!(session.game.current_player(), Some(Player::One));
                    assert!(session.snapshot("test").exchanged_this_turn);
                }
                Action::Pass => human_pass = true,
                Action::Play { .. } => {}
            }

            for (index, applied_action) in applied.iter().enumerate().skip(1) {
                assert_eq!(applied_action.player, Player::Two);
                match applied_action.action {
                    Action::Exchange(_) => {
                        ai_exchange = true;
                        assert!(applied.get(index + 1).is_some());
                    }
                    Action::Pass => ai_pass = true,
                    Action::Play { .. } => {}
                }
            }
        }

        let snapshot = session.snapshot("test");
        assert!(snapshot.legal_actions.is_empty());
        assert!(snapshot.current_player.is_none());
        assert!(matches!(
            (seed, snapshot.outcome),
            (0, Some(End::Win { .. })) | (7, Some(End::Draw))
        ));
    }

    assert!(human_exchange && ai_exchange && human_pass && ai_pass);
}
