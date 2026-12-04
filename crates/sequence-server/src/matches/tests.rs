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

fn session(seed: u64, policy: Box<dyn MatchPolicy>, now: Instant) -> Session<'static> {
    Session {
        game: game(seed, 512),
        human: Player::One,
        policy: Some(policy),
        random: RandomAgent::new(seed),
        timed_out: Vec::new(),
        deadline: Some(now + TURN_TIME),
        failed: false,
    }
}

#[test]
fn failed_reply_preserves_the_accepted_human_move() {
    let now = Instant::now();
    let mut session = session(42, Box::new(FailsOnce(true)), now);
    let action = session.game.active_view().unwrap().legal_actions[0];
    session
        .submit(
            Submit {
                revision: 0,
                action: action.into(),
            },
            now,
        )
        .unwrap();
    assert_eq!(session.revision(), 1);
    assert!(session.deadline.is_none());

    let result = session.ai_job("test".to_owned()).run();
    session.complete_ai(result, now);
    let snapshot = session.snapshot("test");
    assert_eq!(snapshot.revision, 1);
    assert_eq!(snapshot.actions[0].action, action.into());
    assert!(matches!(snapshot.outcome, Some(End::ServerError)));
}

#[test]
fn the_deadline_wins_at_thirty_seconds() {
    let now = Instant::now();
    let mut session = session(42, Box::new(AvoidSequences), now);
    let legal = session.game.active_view().unwrap().legal_actions;
    let action = legal[0];

    assert!(matches!(
        session.submit(
            Submit {
                revision: 0,
                action: action.into()
            },
            now + TURN_TIME
        ),
        Err(Error::TurnExpired)
    ));
    assert_eq!(session.revision(), 0);
    session.expire_turn(now + TURN_TIME);
    let snapshot = session.snapshot("test");
    assert!(snapshot.actions[0].timed_out);
    assert!(
        legal
            .into_iter()
            .any(|action| snapshot.actions[0].action == action.into())
    );
    assert!(session.deadline.is_none());
    assert!(matches!(
        session.submit(
            Submit {
                revision: 0,
                action: action.into()
            },
            now + TURN_TIME
        ),
        Err(Error::StaleRevision)
    ));

    let result = session.ai_job("test".to_owned()).run();
    session.complete_ai(result, now + TURN_TIME + Duration::from_secs(1));
    assert_eq!(
        session.deadline,
        Some(now + TURN_TIME * 2 + Duration::from_secs(1))
    );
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
        let now = Instant::now();
        let mut session = session(seed, policy, now);
        while let Some(view) = session.game.active_view() {
            assert_eq!(view.player, Player::One);
            let action = if seed == 7 {
                AvoidSequences.choose_action(&view).unwrap()
            } else {
                view.legal_actions[0]
            };
            let revision = session.game.action_count();
            session
                .submit(
                    Submit {
                        revision,
                        action: action.into(),
                    },
                    now + Duration::from_secs(5),
                )
                .unwrap();
            if session.needs_ai() {
                let result = session.ai_job("test".to_owned()).run();
                session.complete_ai(result, now);
            }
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
                    assert_eq!(session.deadline, Some(now + TURN_TIME));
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

#[test]
fn auto_play_continues_after_a_forced_exchange() {
    let now = Instant::now();
    let mut session = session(7, Box::new(AvoidSequences), now);

    while let Some(view) = session.game.active_view() {
        if view
            .legal_actions
            .iter()
            .all(|action| matches!(action, Action::Exchange(_)))
        {
            let start = session.revision();
            session.expire_turn(now + TURN_TIME);
            let snapshot = session.snapshot("test");
            let timed = &snapshot.actions[start..];
            assert_eq!(timed.len(), 2);
            assert!(matches!(timed[0].action, WireAction::Exchange { .. }));
            assert!(matches!(
                timed[1].action,
                WireAction::Play { .. } | WireAction::Pass {}
            ));
            assert!(timed.iter().all(|action| action.timed_out));
            return;
        }
        let action = AvoidSequences.choose_action(&view).unwrap();
        session
            .submit(
                Submit {
                    revision: session.revision(),
                    action: action.into(),
                },
                now,
            )
            .unwrap();
        if session.needs_ai() {
            let result = session.ai_job("test".to_owned()).run();
            session.complete_ai(result, now);
        }
    }

    panic!("the test deal did not reach a forced exchange");
}
