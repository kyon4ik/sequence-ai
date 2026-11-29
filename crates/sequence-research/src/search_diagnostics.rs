use std::path::Path;

use sequence_game::{Action, Game, Outcome, Player, PlayerView};
use sequence_match::{EvaluationReport, MatchEnd, Replay};
use serde::Serialize;

use crate::{
    Result,
    dqn::search::immediate_win,
    experiment::{PolicyKind, Seat},
};

#[derive(Serialize)]
struct GameTactics {
    game_id: usize,
    shuffle_seed: u64,
    seat: Seat,
    immediate_win_opportunities: usize,
    missed_immediate_wins: usize,
    opponent_won_on_next_turn: bool,
    opponent_won_on_first_action: bool,
    blocking_play_available: bool,
}

pub fn write(path: &Path, policies: [PolicyKind; 2], report: &EvaluationReport) -> Result<()> {
    let mut writer = csv::Writer::from_path(path)?;
    let seats = [Seat::One, Seat::Two];
    for (pair_index, pair) in report.pairs.iter().enumerate() {
        for (swap, game) in pair.iter().enumerate() {
            let replay = game
                .replay
                .as_ref()
                .expect("search evaluation captures actions");
            let game_id = 2 * pair_index + swap + 1;
            for (index, policy) in policies.iter().enumerate() {
                if *policy == PolicyKind::Ismcts {
                    writer.serialize(tactics(replay, game_id, seats[(index + swap) % 2])?)?;
                }
            }
        }
    }
    writer.flush()?;
    Ok(())
}

fn tactics(replay: &Replay, game_id: usize, seat: Seat) -> Result<GameTactics> {
    let player = Player::from(seat);
    let opponent = player.opponent();
    let last_decision = replay
        .actions
        .iter()
        .rposition(|action| action.player == player);
    let opponent_won_on_next_turn =
        replay.end == MatchEnd::Completed(Outcome::Win(opponent)) && last_decision.is_some();
    let before_loss = move_before_immediate_loss(replay, player);

    let mut counts = GameTactics {
        game_id,
        shuffle_seed: replay.config.game.shuffle_seed,
        seat,
        immediate_win_opportunities: 0,
        missed_immediate_wins: 0,
        opponent_won_on_next_turn,
        opponent_won_on_first_action: before_loss.is_some(),
        blocking_play_available: false,
    };

    replay.play(|_, position| {
        let index = position.action_count();
        if position.current_player() != Some(player) {
            return;
        }
        let view = position.game().view(player);
        let action = replay.actions[index].action;
        if immediate_win(&view).is_some() {
            counts.immediate_win_opportunities += 1;
            counts.missed_immediate_wins += usize::from(
                !view
                    .preview_play(action)
                    .is_some_and(|preview| preview.wins),
            );
        }
        if Some(index) == before_loss {
            counts.blocking_play_available = has_block(position.game(), &view, action);
        }
    })?;
    Ok(counts)
}

pub(crate) fn missed_block(replay: &Replay, player: Player) -> Result<bool> {
    let Some(index) = move_before_immediate_loss(replay, player) else {
        return Ok(false);
    };
    let mut available = false;
    replay.play(|_, position| {
        if position.action_count() == index {
            let game = position.game();
            available = has_block(game, &game.view(player), replay.actions[index].action);
        }
    })?;
    Ok(available)
}

fn move_before_immediate_loss(replay: &Replay, player: Player) -> Option<usize> {
    let index = replay.actions.len().checked_sub(2)?;
    (replay.end == MatchEnd::Completed(Outcome::Win(player.opponent()))
        && replay.actions[index].player == player)
        .then_some(index)
}

fn has_block(game: &Game, view: &PlayerView<'_>, chosen: Action) -> bool {
    // The recorded opponent hand is available only in this offline diagnosis.
    let opponent = view.player.opponent();
    view.legal_actions.iter().copied().any(|action| {
        if action == chosen || !matches!(action, Action::Play { .. }) {
            return false;
        }
        let mut alternative = game.clone();
        alternative
            .apply(view.player, action)
            .expect("the replay view contains legal actions");
        alternative.current_player() == Some(opponent)
            && immediate_win(&alternative.view(opponent)).is_none()
    })
}
