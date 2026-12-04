mod admission;
mod agents;
mod http;
mod matches;

use std::{
    fs,
    net::SocketAddr,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::Parser;
use serde::Deserialize;

use crate::{
    admission::{MAX_SEATS, Matches},
    agents::{AgentConfig, Checkpoints, Registry},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(version, about = "Serve human-vs-AI Sequence matches")]
struct Cli {
    /// JSON server config, with checkpoint paths relative to this file
    #[arg(long)]
    config: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(default = "default_bind")]
    bind: SocketAddr,
    #[serde(default = "default_capacity")]
    max_matches: NonZeroUsize,
    #[serde(default = "default_action_limit")]
    action_limit: NonZeroUsize,
    agents: Vec<AgentConfig>,
}

fn default_bind() -> SocketAddr {
    ([127, 0, 0, 1], 8080).into()
}

fn default_capacity() -> NonZeroUsize {
    NonZeroUsize::new(MAX_SEATS).unwrap()
}

fn default_action_limit() -> NonZeroUsize {
    NonZeroUsize::new(512).unwrap()
}

fn run(path: &Path) -> Result<()> {
    let mut config: Config = serde_json::from_reader(
        fs::File::open(path)
            .map_err(|error| format!("could not open {}: {error}", path.display()))?,
    )
    .map_err(|error| format!("invalid config {}: {error}", path.display()))?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()?;
    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    let checkpoints = Checkpoints::load(directory, &mut config.agents)?;
    let agents = Registry::new(config.agents, &checkpoints)?;
    let matches = Matches::new(&agents, config.max_matches, config.action_limit);
    http::serve(config.bind, &agents, matches)
}

fn main() -> ExitCode {
    match run(&Cli::parse().config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
