use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io,
    path::{Path, PathBuf},
};

use burn::tensor::Device;
use dyn_clone::DynClone;
use sequence_agents::{HeuristicAgent, Policy};
use sequence_dqn::{
    model::{GreedyPolicy, Network},
    observation::Architecture,
    search::{SearchPolicy, SearchSettings},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::Result;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentConfig {
    id: String,
    name: String,
    policy: PolicyConfig,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum PolicyConfig {
    Heuristic {},
    GreedyDqn {
        checkpoint: PathBuf,
        architecture: Option<Architecture>,
    },
    Ismcts {
        checkpoint: PathBuf,
        search: SearchSettings,
    },
}

impl PolicyConfig {
    fn checkpoint(&mut self) -> Option<&mut PathBuf> {
        match self {
            Self::Heuristic {} => None,
            Self::GreedyDqn { checkpoint, .. } | Self::Ismcts { checkpoint, .. } => {
                Some(checkpoint)
            }
        }
    }

    fn build<'a>(self, models: &'a Checkpoints) -> Result<(Factory<'a>, PolicyDetails)> {
        let device = &models.device;
        match self {
            Self::Heuristic {} => Ok((
                Box::new(|seed| Box::new(HeuristicAgent::new(seed))),
                PolicyDetails::Heuristic,
            )),
            Self::GreedyDqn {
                checkpoint,
                architecture,
            } => {
                let model = &models.networks[&checkpoint];
                let network = &model.network;
                let actual = network.architecture();
                if let Some(expected) = architecture
                    && actual != expected
                {
                    return Err(format!(
                        "checkpoint {} has architecture {actual:?}, expected {expected:?}",
                        checkpoint.display(),
                    )
                    .into());
                }
                Ok((
                    Box::new(move |_| Box::new(GreedyPolicy { network, device })),
                    PolicyDetails::GreedyDqn {
                        checkpoint_sha256: model.sha256.clone(),
                        architecture: actual,
                    },
                ))
            }
            Self::Ismcts { checkpoint, search } => {
                let model = &models.networks[&checkpoint];
                let network = &model.network;
                Ok((
                    Box::new(move |seed| {
                        Box::new(SearchPolicy::new(network, device, search, seed))
                    }),
                    PolicyDetails::Ismcts {
                        checkpoint_sha256: model.sha256.clone(),
                        architecture: network.architecture(),
                        search,
                    },
                ))
            }
        }
    }
}

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PolicyDetails {
    Heuristic,
    GreedyDqn {
        checkpoint_sha256: String,
        architecture: Architecture,
    },
    Ismcts {
        checkpoint_sha256: String,
        architecture: Architecture,
        search: SearchSettings,
    },
}

pub trait MatchPolicy: Policy + DynClone + Send {}

impl<T: Policy + Clone + Send> MatchPolicy for T {}

dyn_clone::clone_trait_object!(MatchPolicy);

type Factory<'a> = Box<dyn Fn(u64) -> Box<dyn MatchPolicy + 'a> + Send + Sync + 'a>;

#[derive(Serialize)]
pub struct Agent<'a> {
    id: String,
    name: String,
    #[serde(skip)]
    factory: Factory<'a>,
    #[serde(skip)]
    details: PolicyDetails,
}

struct Checkpoint {
    network: Network,
    sha256: String,
}

pub struct Checkpoints {
    device: Device,
    networks: BTreeMap<PathBuf, Checkpoint>,
}

impl Checkpoints {
    pub fn load(directory: &Path, entries: &mut [AgentConfig]) -> Result<Self> {
        if entries.is_empty() {
            return Err("at least one agent is required".into());
        }

        let mut ids = BTreeSet::new();
        for entry in entries.iter() {
            if entry.id.is_empty()
                || entry.id.len() > 64
                || !entry
                    .id
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
                || entry.name.trim().is_empty()
            {
                return Err(format!("invalid agent ID or name for {:?}", entry.id).into());
            }
            if !ids.insert(&entry.id) {
                return Err(format!("duplicate agent ID {:?}", entry.id).into());
            }
        }

        let device = Device::flex();
        let mut networks = BTreeMap::new();
        for entry in entries {
            if let Some(checkpoint) = entry.policy.checkpoint() {
                let path = directory.join(&*checkpoint);
                *checkpoint = path
                    .canonicalize()
                    .map_err(|error| format!("could not locate {}: {error}", path.display()))?;
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    networks.entry(checkpoint.clone())
                {
                    let mut hash = Sha256::new();
                    File::open(&checkpoint)
                        .and_then(|mut file| io::copy(&mut file, &mut hash))
                        .map_err(|error| {
                            format!("could not hash {}: {error}", checkpoint.display())
                        })?;
                    let network = Network::load(checkpoint, &device).map_err(|error| {
                        format!(
                            "could not load checkpoint {}: {error}",
                            checkpoint.display()
                        )
                    })?;
                    slot.insert(Checkpoint {
                        network,
                        sha256: hex::encode(hash.finalize()),
                    });
                }
            }
        }

        Ok(Self { device, networks })
    }
}

pub struct Registry<'a>(Vec<Agent<'a>>);

impl<'a> Registry<'a> {
    pub fn new(entries: Vec<AgentConfig>, models: &'a Checkpoints) -> Result<Self> {
        let agents = entries
            .into_iter()
            .map(|entry| {
                let (factory, details) = entry.policy.build(models)?;
                Ok(Agent {
                    id: entry.id,
                    name: entry.name,
                    factory,
                    details,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self(agents))
    }

    pub fn list(&self) -> &[Agent<'a>] {
        &self.0
    }

    pub fn contains(&self, id: &str) -> bool {
        self.find(id).is_some()
    }

    pub fn build(&self, id: &str, seed: u64) -> Option<Box<dyn MatchPolicy + 'a>> {
        self.find(id).map(|agent| (agent.factory)(seed))
    }

    pub fn details(&self, id: &str) -> Option<&PolicyDetails> {
        self.find(id).map(|agent| &agent.details)
    }

    fn find(&self, id: &str) -> Option<&Agent<'a>> {
        self.0.iter().find(|agent| agent.id == id)
    }
}
