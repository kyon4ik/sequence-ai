mod admission;
mod agents;
mod archive;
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
use tracing_subscriber::EnvFilter;

use crate::{
    admission::{MAX_SEATS, Matches},
    agents::{AgentConfig, Checkpoints, Registry},
    archive::Archive,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(version, about = "Serve human-vs-AI Sequence matches")]
struct Cli {
    /// JSON server config, with checkpoint paths relative to this file
    #[arg(long)]
    config: PathBuf,
    /// Save ended games to this SQLite file
    #[arg(long, env = "SEQUENCE_DATABASE_PATH", value_name = "PATH")]
    database: Option<PathBuf>,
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

fn run(path: &Path, database: Option<&Path>) -> Result<()> {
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
    let archive = database
        .map(|path| {
            Archive::open(path).map_err(|error| {
                format!("could not open game archive at {}: {error}", path.display())
            })
        })
        .transpose()?;
    http::serve(config.bind, &agents, matches, archive)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let filter = EnvFilter::builder()
        .with_default_directive("sequence_server=info".parse().expect("default log filter"))
        .from_env_lossy();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .with_ansi(false)
        .init();
    std::panic::set_hook(Box::new(|panic| {
        tracing::error!(location = ?panic.location(), "server thread panicked");
    }));

    match run(&cli.config, cli.database.as_deref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!(%error, "server stopped");
            ExitCode::FAILURE
        }
    }
}
