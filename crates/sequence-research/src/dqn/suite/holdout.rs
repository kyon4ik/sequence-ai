use std::{cell::Cell, collections::BTreeSet, fs, num::NonZeroUsize, path::PathBuf};

use burn::tensor::Device;
use clap::Args;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPoolBuilder;
use sequence_game::{Outcome, Player};
use sequence_match::MatchEnd;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    Result,
    experiment::{AgentKind, GameEnd},
    search_diagnostics,
};

use super::{
    Arm, Backend, Evaluation, Network, discover_runs,
    evaluation::{Tactics, match_config, play_opponent},
    for_checkpoints, read_config, sampling,
};

#[derive(Args)]
pub struct Options {
    /// JSON config naming the two arms (baseline first) and their shared holdout panel
    config: PathBuf,
    /// New report directory
    #[arg(short, long, default_value = "results/dqn-holdout")]
    output: PathBuf,
    /// Number of CPU workers for evaluating checkpoints
    #[arg(short, long)]
    jobs: Option<NonZeroUsize>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    runs_directory: PathBuf,
    arms: [Arm; 2],
    seeds: Vec<u64>,
    target_decisions: NonZeroUsize,
    device: Backend,
    action_limit: NonZeroUsize,
    holdout: Evaluation,
    bootstrap_seed: u64,
    bootstrap_replicates: NonZeroUsize,
}

#[derive(Serialize)]
struct Game {
    shuffle_seed: u64,
    learner_seat: usize,
    greedy_outcome: GameEnd,
    first_legal_win_replay_outcome: GameEnd,
    reached_winning_position: bool,
    missed_block: bool,
}

#[derive(Clone, Copy, Default, Serialize)]
struct Counts {
    games: usize,
    greedy_wins: usize,
    greedy_losses: usize,
    greedy_cutoffs: usize,
    games_with_winning_position: usize,
    losses_with_missed_block: usize,
}

impl Counts {
    fn record(&mut self, game: &Game) {
        use GameEnd::{ActionLimit, PlayerOneWin, PlayerTwoWin};
        match (game.greedy_outcome, game.learner_seat) {
            (PlayerOneWin, 1) | (PlayerTwoWin, 2) => self.greedy_wins += 1,
            (PlayerOneWin | PlayerTwoWin, _) => self.greedy_losses += 1,
            (ActionLimit, _) => self.greedy_cutoffs += 1,
            _ => {}
        }
        self.games += 1;
        self.games_with_winning_position += usize::from(game.reached_winning_position);
        self.losses_with_missed_block += usize::from(game.missed_block);
    }

    fn add(&mut self, other: Self) {
        self.games += other.games;
        self.greedy_wins += other.greedy_wins;
        self.greedy_losses += other.greedy_losses;
        self.greedy_cutoffs += other.greedy_cutoffs;
        self.games_with_winning_position += other.games_with_winning_position;
        self.losses_with_missed_block += other.losses_with_missed_block;
    }

    fn rates(self) -> [Option<f64>; 3] {
        let rate = |numerator, denominator| {
            (denominator > 0).then(|| numerator as f64 / denominator as f64)
        };
        [
            rate(self.greedy_wins, self.games - self.greedy_cutoffs),
            rate(self.games_with_winning_position, self.games),
            rate(self.losses_with_missed_block, self.games),
        ]
    }
}

const METRICS: [&str; 3] = [
    "greedy_win_rate",
    "winning_position_rate",
    "missed_block_rate",
];

pub fn run(options: Options) -> Result<()> {
    if options.output.try_exists()? {
        return Err(format!(
            "{} already exists. Choose a new --output directory.",
            options.output.display()
        )
        .into());
    }
    let config: Config = read_config(&options.config)?;
    let runs = discover_runs(
        &config.runs_directory,
        &config.arms,
        &config.seeds,
        &[&config.holdout],
    )?;
    for run in &runs {
        if run.checkpoints[run.last()].episode != run.planned_episodes.get() {
            return Err(format!(
                "{} has no checkpoint for its final planned episode ({})",
                run.directory.display(),
                run.planned_episodes
            )
            .into());
        }
    }
    let target = runs
        .iter()
        .fold(config.target_decisions.get(), |target, run| {
            target.min(run.checkpoints[run.last()].decisions)
        });
    let checkpoints: BTreeSet<_> = runs
        .iter()
        .enumerate()
        .map(|(index, run)| {
            let checkpoint = sampling::nearest_index(
                run.checkpoints.iter().map(|saved| saved.decisions),
                target,
            )
            .expect("discovered runs have at least one checkpoint");
            (index, checkpoint)
        })
        .collect();

    let jobs = options.jobs.map_or_else(
        || match config.device {
            Backend::Cpu => std::thread::available_parallelism()
                .map_or(1, NonZeroUsize::get)
                .min(runs.len()),
            Backend::Cuda => 1,
        },
        NonZeroUsize::get,
    );
    let pool = ThreadPoolBuilder::new().num_threads(jobs).build()?;
    eprintln!(
        "Evaluating {} checkpoints near {target} learner decisions on {} paired deals",
        checkpoints.len(),
        config.holdout.deal_count
    );
    let results = for_checkpoints(&pool, &runs, &checkpoints, |_, _, checkpoint| {
        let device = config.device.device()?;
        let network = Network::load(&checkpoint.path, &device)?;
        play(&network, &device, &config)
    })?;

    let parent = options
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::tempdir_in(parent)?;
    let mut csv = csv::WriterBuilder::new()
        .has_headers(false)
        .from_path(staging.path().join("games.csv"))?;
    csv.write_record([
        "arm",
        "training_seed",
        "shuffle_seed",
        "learner_seat",
        "greedy_outcome",
        "first_legal_win_replay_outcome",
        "reached_winning_position",
        "missed_block",
    ])?;
    let mut by_deal = vec![[Counts::default(); 2]; config.holdout.deal_count.get()];
    let mut by_run = Vec::new();
    for ((index, checkpoint), games) in results {
        let run = &runs[index];
        let arm = &config.arms[run.arm].directory;
        let mut counts = Counts::default();
        for game in games {
            let deal = (game.shuffle_seed - config.holdout.first_shuffle_seed) as usize;
            by_deal[deal][run.arm].record(&game);
            counts.record(&game);
            csv.serialize((arm, run.seed, game))?;
        }
        by_run.push(json!({
            "arm": arm,
            "training_seed": run.seed,
            "checkpoint": run.checkpoints[checkpoint],
            "counts": counts,
            "rates": rates_json(counts),
        }));
    }
    csv.flush()?;

    let totals = by_deal
        .iter()
        .fold([Counts::default(); 2], |mut totals, deal| {
            for (total, &counts) in totals.iter_mut().zip(deal) {
                total.add(counts);
            }
            totals
        });
    let arms = config
        .arms
        .iter()
        .zip(totals)
        .map(|(arm, counts)| {
            json!({
                "arm": arm,
                "counts": counts,
                "rates": rates_json(counts),
            })
        })
        .collect::<Vec<_>>();
    let intervals = paired_intervals(&by_deal, &config);
    let deltas = differences(totals);
    let comparisons = std::array::from_fn::<_, 3, _>(|i| {
        json!({
            "metric": METRICS[i],
            "second_arm_minus_first": deltas[i],
            "deal_paired_ci_95": intervals[i],
        })
    });
    let summary = json!({
        "config": config,
        "effective_target_decisions": target,
        "opponent": AgentKind::Heuristic,
        "arms": arms,
        "runs": by_run,
        "comparisons": comparisons,
    });
    fs::write(
        staging.path().join("summary.json"),
        serde_json::to_string_pretty(&summary)? + "\n",
    )?;
    fs::rename(staging.path(), &options.output)?;
    println!("Results saved to {}", options.output.display());
    Ok(())
}

fn play(network: &Network, device: &Device, settings: &Config) -> Result<Vec<Game>> {
    let opponent = AgentKind::Heuristic;
    let mut config = match_config(&settings.holdout, settings.action_limit)?;
    config.policy_ids[1] = opponent.to_string();
    config.capture_replays = true;
    let greedy = play_opponent(network, device, &config, opponent, None)?;

    config.capture_replays = false;
    let override_win = Cell::new(Tactics::new(true));
    let first_win = play_opponent(network, device, &config, opponent, Some(&override_win))?;

    let mut games = Vec::with_capacity(config.shuffle_seeds.len() * 2);
    for (greedy_pair, first_win_pair) in greedy.pairs.iter().zip(&first_win.pairs) {
        for ((greedy, first_win), learner) in greedy_pair
            .iter()
            .zip(first_win_pair)
            .zip([Player::One, Player::Two])
        {
            let replay = greedy
                .replay
                .as_ref()
                .expect("greedy evaluation captures replays");
            games.push(Game {
                shuffle_seed: greedy.config.game.shuffle_seed,
                learner_seat: learner.index() + 1,
                greedy_outcome: greedy.end.into(),
                first_legal_win_replay_outcome: first_win.end.into(),
                reached_winning_position: first_win.end
                    == MatchEnd::Completed(Outcome::Win(learner)),
                missed_block: search_diagnostics::missed_block(replay, learner)?,
            });
        }
    }
    Ok(games)
}

fn rates_json(counts: Counts) -> serde_json::Value {
    METRICS
        .into_iter()
        .zip(counts.rates())
        .map(|(metric, rate)| (metric.to_owned(), json!(rate)))
        .collect()
}

fn differences([baseline, experiment]: [Counts; 2]) -> [Option<f64>; 3] {
    let baseline = baseline.rates();
    let experiment = experiment.rates();
    std::array::from_fn(|i| Some(experiment[i]? - baseline[i]?))
}

fn paired_intervals(deals: &[[Counts; 2]], config: &Config) -> [Option<[f64; 2]>; 3] {
    if deals.len() < 2 {
        return [None; 3];
    }
    let replicates = config.bootstrap_replicates.get();
    let mut rng = ChaCha8Rng::seed_from_u64(config.bootstrap_seed);
    let mut samples = METRICS.map(|_| Vec::with_capacity(replicates));
    for _ in 0..replicates {
        let mut totals = [Counts::default(); 2];
        for _ in deals {
            let draw = deals[rng.random_range(0..deals.len())];
            for (total, counts) in totals.iter_mut().zip(draw) {
                total.add(counts);
            }
        }
        for (samples, delta) in samples.iter_mut().zip(differences(totals)) {
            samples.extend(delta);
        }
    }
    samples.map(|mut samples| {
        if samples.len() != replicates {
            return None;
        }
        samples.sort_unstable_by(f64::total_cmp);
        Some([0.025, 0.975].map(|q| samples[(q * (replicates - 1) as f64).round() as usize]))
    })
}
