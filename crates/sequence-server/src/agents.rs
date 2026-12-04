use std::{
    collections::{BTreeMap, BTreeSet},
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

    fn factory<'a>(self, models: &'a Checkpoints) -> Result<Factory<'a>> {
        let device = &models.device;
        match self {
            Self::Heuristic {} => Ok(Box::new(|seed| Box::new(HeuristicAgent::new(seed)))),
            Self::GreedyDqn {
                checkpoint,
                architecture,
            } => {
                let network = &models.networks[&checkpoint];
                if let Some(expected) = architecture
                    && network.architecture() != expected
                {
                    return Err(format!(
                        "checkpoint {} has architecture {:?}, expected {expected:?}",
                        checkpoint.display(),
                        network.architecture()
                    )
                    .into());
                }
                Ok(Box::new(move |_| {
                    Box::new(GreedyPolicy { network, device })
                }))
            }
            Self::Ismcts { checkpoint, search } => {
                let network = &models.networks[&checkpoint];
                Ok(Box::new(move |seed| {
                    Box::new(SearchPolicy::new(network, device, search, seed))
                }))
            }
        }
    }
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
}

pub struct Checkpoints {
    device: Device,
    networks: BTreeMap<PathBuf, Network>,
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
                    let network = Network::load(checkpoint, &device).map_err(|error| {
                        format!(
                            "could not load checkpoint {}: {error}",
                            checkpoint.display()
                        )
                    })?;
                    slot.insert(network);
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
                Ok(Agent {
                    id: entry.id,
                    name: entry.name,
                    factory: entry.policy.factory(models)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self(agents))
    }

    pub fn list(&self) -> &[Agent<'a>] {
        &self.0
    }

    pub fn contains(&self, id: &str) -> bool {
        self.0.iter().any(|agent| agent.id == id)
    }

    pub fn build(&self, id: &str, seed: u64) -> Option<Box<dyn MatchPolicy + 'a>> {
        self.0
            .iter()
            .find(|agent| agent.id == id)
            .map(|agent| (agent.factory)(seed))
    }
}
