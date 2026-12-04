use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant, SystemTime},
};

use serde::Serialize;
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc, oneshot};

use crate::{
    agents::Registry,
    archive::{self, Archive, EndReason, GameRecord},
    matches::{
        AiJob, AiResult, Create, Created, End, Error, Session, Snapshot, StateView, Submit,
        random_bytes,
    },
};

pub const MAX_SEATS: usize = 100;
const MAX_WAITING: usize = 500;
const MAX_FINISHED: usize = 100;
const INACTIVITY: Duration = Duration::from_secs(120);
const RESERVATION: Duration = Duration::from_secs(20);
const FINISHED_RETENTION: Duration = Duration::from_secs(120);

type Reply<T> = oneshot::Sender<Result<T, Error>>;

#[derive(Clone)]
pub struct Requests {
    moves: mpsc::Sender<Command>,
    other: mpsc::Sender<Command>,
}

impl Requests {
    pub async fn send<T>(&self, command: impl FnOnce(Reply<T>) -> Command) -> Result<T, Error> {
        let (reply, receive) = oneshot::channel();
        let command = command(reply);
        let requests = if matches!(command, Command::Submit(..)) {
            &self.moves
        } else {
            &self.other
        };
        requests.try_send(command).map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => Error::Busy,
            mpsc::error::TrySendError::Closed(_) => Error::Internal,
        })?;
        receive.await.map_err(|_| Error::Internal)?
    }
}

#[derive(Serialize)]
pub struct Ticket {
    ticket_id: String,
    token: String,
    position: usize,
}

#[derive(Serialize)]
pub struct QueueStatus {
    position: usize,
}

pub enum Admission {
    Created(Created),
    Queued(Ticket),
}

pub enum Command {
    Open(Create, Option<String>, Reply<Admission>),
    QueueStatus(String, String, Reply<QueueStatus>),
    Claim(String, String, Reply<Created>),
    Cancel(String, String, Reply<()>),
    Get(String, String, Option<usize>, Reply<Option<StateView>>),
    Submit(String, String, Submit, Reply<StateView>),
    Delete(String, String, Reply<()>),
}

enum State<'a> {
    Waiting {
        request: Create,
        last_seen: Instant,
        reservation: Option<Instant>,
    },
    Active(Box<Active<'a>>),
    Finished {
        snapshot: Arc<Snapshot>,
        until: Instant,
    },
}

struct Entry<'a> {
    token: String,
    state: State<'a>,
}

impl Entry<'_> {
    fn expired(&self, now: Instant) -> bool {
        match &self.state {
            State::Waiting {
                last_seen,
                reservation,
                ..
            } => {
                now.duration_since(*last_seen) >= INACTIVITY
                    || reservation.is_some_and(|until| now >= until)
            }
            State::Active(active) => now.duration_since(active.last_seen) >= INACTIVITY,
            State::Finished { until, .. } => now >= *until,
        }
    }
}

struct Active<'a> {
    session: Session<'a>,
    snapshot: Arc<Snapshot>,
    started_at: SystemTime,
    last_seen: Instant,
}

pub struct Matches<'registry, 'a> {
    agents: &'registry Registry<'a>,
    capacity: usize,
    action_limit: NonZeroUsize,
    entries: HashMap<String, Entry<'a>>,
    waiting: VecDeque<String>,
    finished: VecDeque<String>,
    ai_ready: VecDeque<String>,
    archive: Option<mpsc::Sender<GameRecord>>,
}

impl<'registry, 'a> Matches<'registry, 'a> {
    pub fn new(
        agents: &'registry Registry<'a>,
        capacity: NonZeroUsize,
        action_limit: NonZeroUsize,
    ) -> Self {
        Self {
            agents,
            capacity: capacity.get().min(MAX_SEATS),
            action_limit,
            entries: HashMap::new(),
            waiting: VecDeque::new(),
            finished: VecDeque::new(),
            ai_ready: VecDeque::new(),
            archive: None,
        }
    }

    pub fn run(
        mut self,
        runtime: &tokio::runtime::Runtime,
        archive: Option<Archive>,
        serve_http: impl AsyncFnOnce(Requests) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        std::thread::scope(|scope| {
            if let Some(archive) = archive {
                let (sender, receiver) = mpsc::channel(archive::QUEUE_CAPACITY);
                std::thread::Builder::new()
                    .name("sequence-archive".into())
                    .spawn_scoped(scope, move || archive.run(receiver))?;
                self.archive = Some(sender);
            }

            let (moves, move_requests) = mpsc::channel(128);
            let (other, other_requests) = mpsc::channel(256);
            let (jobs, mut job_queue) = mpsc::channel::<AiJob<'a>>(1);
            let (finished, results) = mpsc::channel(1);
            std::thread::Builder::new()
                .name("sequence-ai".into())
                .spawn_scoped(scope, move || {
                    while let Some(job) = job_queue.blocking_recv() {
                        if finished.blocking_send(job.run()).is_err() {
                            break;
                        }
                    }
                })?;

            // HTTP tasks own command senders, so policies can keep borrowing the
            // shared model registry while both the coordinator and worker are running.
            runtime.block_on(async {
                tokio::select! {
                    result = serve_http(Requests { moves, other }) => result,
                    () = self.coordinate(move_requests, other_requests, jobs, results) => {
                        Err(std::io::Error::other("match coordinator stopped"))
                    }
                }
            })
        })
    }

    async fn coordinate(
        mut self,
        mut moves: mpsc::Receiver<Command>,
        mut other: mpsc::Receiver<Command>,
        jobs: mpsc::Sender<AiJob<'a>>,
        mut results: mpsc::Receiver<AiResult<'a>>,
    ) {
        let mut tick = tokio::time::interval(Duration::from_millis(50));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut ai_busy = false;
        loop {
            tokio::select! {
                biased;
                _ = tick.tick() => self.sweep(Instant::now()),
                result = results.recv() => {
                    let Some(result) = result else { break };
                    ai_busy = false;
                    self.complete_ai(result, Instant::now());
                }
                Some(command) = moves.recv() => self.handle(command, Instant::now()),
                Some(command) = other.recv() => self.handle(command, Instant::now()),
            }
            if !ai_busy && let Some(id) = self.ai_ready.pop_front() {
                let State::Active(active) =
                    &mut self.entries.get_mut(&id).expect("ready match").state
                else {
                    unreachable!("only active matches can be queued for AI");
                };
                if jobs.try_send(active.session.ai_job(id)).is_err() {
                    break;
                }
                ai_busy = true;
            }
        }
    }

    fn handle(&mut self, command: Command, now: Instant) {
        match command {
            Command::Open(request, token, reply) => {
                let _ = reply.send(self.open(request, token, now));
            }
            Command::QueueStatus(id, token, reply) => {
                let _ = reply.send(self.queue_status(&id, &token, now));
            }
            Command::Claim(id, token, reply) => {
                let _ = reply.send(self.claim(&id, &token, now));
            }
            Command::Cancel(id, token, reply) => {
                let _ = reply.send(self.delete(&id, &token, true, now));
            }
            Command::Get(id, token, since, reply) => {
                let _ = reply.send(self.get(&id, &token, since, now));
            }
            Command::Submit(id, token, submit, reply) => {
                let _ = reply.send(self.submit(&id, &token, submit, now));
            }
            Command::Delete(id, token, reply) => {
                let _ = reply.send(self.delete(&id, &token, false, now));
            }
        }
    }

    fn open(
        &mut self,
        request: Create,
        token: Option<String>,
        now: Instant,
    ) -> Result<Admission, Error> {
        if request.human_seat > 1 {
            return Err(Error::InvalidSeat);
        }
        if !self.agents.contains(&request.opponent) {
            return Err(Error::UnknownOpponent);
        }

        if let Some(token) = token.as_deref()
            && let Some(id) = self.entries.iter().find_map(|(id, entry)| {
                bool::from(entry.token.as_bytes().ct_eq(token.as_bytes())).then(|| id.clone())
            })
        {
            if self.entries[&id].expired(now) {
                self.remove(&id, EndReason::Inactive);
            } else if matches!(self.entries[&id].state, State::Waiting { .. }) {
                let status = self.queue_status(&id, token, now)?;
                return Ok(Admission::Queued(Ticket {
                    ticket_id: id,
                    token: token.to_owned(),
                    position: status.position,
                }));
            } else {
                return Ok(Admission::Created(self.existing(&id, token, now)?));
            }
        }
        self.promote(now);

        let has_seat = self.has_seat();
        if !has_seat && self.waiting.len() >= MAX_WAITING {
            return Err(Error::QueueFull);
        }
        let token = match token {
            Some(token) => token,
            None => hex::encode(random_bytes::<32>()?),
        };
        let id = loop {
            let id = hex::encode(random_bytes::<16>()?);
            if !self.entries.contains_key(&id) {
                break id;
            }
        };

        if has_seat {
            let active = self.start(&id, &request, now)?;
            let snapshot = active.view(now);
            self.entries.insert(
                id.clone(),
                Entry {
                    token: token.clone(),
                    state: State::Active(active),
                },
            );
            self.refresh(&id, now);
            Ok(Admission::Created(Created { token, snapshot }))
        } else {
            self.entries.insert(
                id.clone(),
                Entry {
                    token: token.clone(),
                    state: State::Waiting {
                        request,
                        last_seen: now,
                        reservation: None,
                    },
                },
            );
            self.waiting.push_back(id.clone());
            Ok(Admission::Queued(Ticket {
                ticket_id: id,
                token,
                position: self.waiting.len(),
            }))
        }
    }

    fn start(&self, id: &str, request: &Create, now: Instant) -> Result<Box<Active<'a>>, Error> {
        let started_at = SystemTime::now();
        let session = Session::new(self.agents, request, self.action_limit, now)?;
        let snapshot = Arc::new(session.snapshot(id));
        tracing::info!(match_id = id, opponent = %request.opponent, human_seat = request.human_seat, "game started");
        Ok(Box::new(Active {
            session,
            snapshot,
            started_at,
            last_seen: now,
        }))
    }

    fn authenticate(
        &mut self,
        id: &str,
        token: &str,
        now: Instant,
    ) -> Result<&mut State<'a>, Error> {
        let entry = self.entries.get_mut(id).ok_or(Error::NotFound)?;
        if !bool::from(entry.token.as_bytes().ct_eq(token.as_bytes())) || entry.expired(now) {
            return Err(Error::NotFound);
        }
        Ok(&mut entry.state)
    }

    fn queue_status(&mut self, id: &str, token: &str, now: Instant) -> Result<QueueStatus, Error> {
        let position = match self.authenticate(id, token, now)? {
            State::Waiting {
                last_seen,
                reservation,
                ..
            } => {
                *last_seen = now;
                if reservation.is_some() {
                    0
                } else {
                    self.waiting
                        .iter()
                        .position(|waiting| waiting == id)
                        .expect("waiting ticket is queued")
                        + 1
                }
            }
            // A browser may still hold its ticket after losing the claim response.
            State::Active(_) | State::Finished { .. } => 0,
        };
        Ok(QueueStatus { position })
    }

    fn claim(&mut self, id: &str, token: &str, now: Instant) -> Result<Created, Error> {
        let request = match self.authenticate(id, token, now)? {
            State::Waiting {
                request,
                reservation: Some(_),
                ..
            } => Create {
                opponent: request.opponent.clone(),
                human_seat: request.human_seat,
            },
            State::Waiting { .. } => return Err(Error::Waiting),
            _ => return self.existing(id, token, now),
        };

        let active = self.start(id, &request, now)?;
        let snapshot = active.view(now);
        self.entries.get_mut(id).expect("reserved ticket").state = State::Active(active);
        self.refresh(id, now);
        Ok(Created {
            token: token.to_owned(),
            snapshot,
        })
    }

    fn existing(&mut self, id: &str, token: &str, now: Instant) -> Result<Created, Error> {
        let snapshot = self
            .get(id, token, None, now)?
            .expect("unconditional snapshot");
        Ok(Created {
            token: token.to_owned(),
            snapshot,
        })
    }

    fn get(
        &mut self,
        id: &str,
        token: &str,
        since: Option<usize>,
        now: Instant,
    ) -> Result<Option<StateView>, Error> {
        let view = match self.authenticate(id, token, now)? {
            State::Active(active) => {
                active.last_seen = now;
                if since == Some(active.snapshot.revision) {
                    return Ok(None);
                }
                active.view(now)
            }
            State::Finished { snapshot, .. } => StateView {
                snapshot: Arc::clone(snapshot),
                turn_remaining_ms: None,
            },
            State::Waiting { .. } => return Err(Error::NotFound),
        };
        Ok(Some(view))
    }

    fn submit(
        &mut self,
        id: &str,
        token: &str,
        request: Submit,
        now: Instant,
    ) -> Result<StateView, Error> {
        let active = match self.authenticate(id, token, now)? {
            State::Active(active) => active,
            State::Finished { snapshot, .. } if request.revision != snapshot.revision => {
                return Err(Error::StaleRevision);
            }
            State::Finished { .. } => return Err(Error::Finished),
            State::Waiting { .. } => return Err(Error::NotFound),
        };
        active.last_seen = now;
        match active.session.submit(request, now) {
            Ok(()) => {}
            Err(Error::TurnExpired) => {
                active.expire_turn(id, now);
                self.refresh(id, now);
                return Err(Error::TurnExpired);
            }
            Err(Error::Internal) => {
                tracing::error!(
                    match_id = id,
                    revision = active.session.revision(),
                    "human action failed"
                );
                return Err(Error::Internal);
            }
            Err(error) => return Err(error),
        }
        Ok(self.refresh(id, now))
    }

    fn delete(&mut self, id: &str, token: &str, waiting: bool, now: Instant) -> Result<(), Error> {
        let state = self.authenticate(id, token, now)?;
        if waiting != matches!(state, State::Waiting { .. }) {
            return Err(Error::NotFound);
        }
        self.remove(id, EndReason::Quit);
        self.promote(now);
        Ok(())
    }

    fn remove(&mut self, id: &str, end: EndReason) {
        match self.entries.remove(id).map(|entry| entry.state) {
            Some(State::Waiting {
                reservation: None, ..
            }) => self.waiting.retain(|waiting| waiting != id),
            Some(State::Finished { .. }) => self.finished.retain(|finished| finished != id),
            Some(State::Active(active)) => {
                active.end(id, end, self.agents, self.archive.as_ref());
                self.ai_ready.retain(|ready| ready != id);
            }
            _ => {}
        }
    }

    fn has_seat(&self) -> bool {
        self.entries.len() - self.waiting.len() - self.finished.len() < self.capacity
    }

    fn promote(&mut self, now: Instant) {
        while self.has_seat() {
            let Some(id) = self.waiting.pop_front() else {
                break;
            };
            let entry = self.entries.get_mut(&id).expect("waiting ticket");
            if entry.expired(now) {
                self.entries.remove(&id);
            } else if let State::Waiting { reservation, .. } = &mut entry.state {
                *reservation = Some(now + RESERVATION);
            }
        }
    }

    fn refresh(&mut self, id: &str, now: Instant) -> StateView {
        let entry = self.entries.get_mut(id).expect("active match");
        let State::Active(active) = &mut entry.state else {
            unreachable!()
        };
        active.snapshot = Arc::new(active.session.snapshot(id));
        let view = active.view(now);
        if let Some(end) = active.session.outcome() {
            active.end(
                id,
                EndReason::Finished(end),
                self.agents,
                self.archive.as_ref(),
            );
            entry.state = State::Finished {
                snapshot: Arc::clone(&view.snapshot),
                until: now + FINISHED_RETENTION,
            };
            self.finished.push_back(id.to_owned());
            if self.finished.len() > MAX_FINISHED {
                let oldest = self.finished.pop_front().expect("finished history");
                self.entries.remove(&oldest);
            }
            self.promote(now);
        } else if active.session.needs_ai() {
            self.ai_ready.push_back(id.to_owned());
        }
        view
    }

    fn complete_ai(&mut self, result: AiResult<'a>, now: Instant) {
        let id = result.job.id.clone();
        if let Some(entry) = self.entries.get_mut(&id)
            && !entry.expired(now)
            && let State::Active(active) = &mut entry.state
            && active.session.revision() == result.job.revision
        {
            active.session.complete_ai(result, now);
            self.refresh(&id, now);
        }
    }

    fn sweep(&mut self, now: Instant) {
        let mut expired = Vec::new();
        let mut timed_out = Vec::new();
        for (id, entry) in &mut self.entries {
            if entry.expired(now) {
                expired.push(id.clone());
            } else if let State::Active(active) = &mut entry.state
                && active
                    .session
                    .deadline
                    .is_some_and(|deadline| now >= deadline)
            {
                active.expire_turn(id, now);
                timed_out.push(id.clone());
            }
        }

        for id in expired {
            self.remove(&id, EndReason::Inactive);
        }
        for id in timed_out {
            self.refresh(&id, now);
        }
        self.promote(now);
    }
}

impl Active<'_> {
    fn expire_turn(&mut self, id: &str, now: Instant) {
        tracing::info!(
            match_id = id,
            revision = self.session.revision(),
            "human turn timed out"
        );
        self.session.expire_turn(now);
        if matches!(self.session.outcome(), Some(End::ServerError)) {
            tracing::error!(
                match_id = id,
                revision = self.session.revision(),
                "timeout action failed"
            );
        }
    }

    fn end(
        &self,
        id: &str,
        end: EndReason,
        agents: &Registry<'_>,
        archive: Option<&mpsc::Sender<GameRecord>>,
    ) {
        let opponent = self.session.opponent();
        tracing::info!(
            match_id = id,
            opponent,
            reason = end.label(),
            winner_seat = end.winner(),
            action_count = self.session.revision(),
            "game ended"
        );

        if let Some(archive) = archive {
            let game = GameRecord {
                id: id.to_owned(),
                opponent_id: opponent.to_owned(),
                human_seat: self.session.human_seat(),
                started_at: self.started_at,
                ended_at: SystemTime::now(),
                end,
                config: self.session.config().clone(),
                policy: agents.details(opponent).expect("active opponent").clone(),
                moves: archive::pack_moves(self.session.history()),
            };
            if let Err(error) = archive.try_send(game) {
                let reason = match error {
                    mpsc::error::TrySendError::Full(_) => "archive queue is full",
                    mpsc::error::TrySendError::Closed(_) => "archive writer stopped",
                };
                tracing::error!(match_id = id, reason, "could not queue game for saving");
            }
        }
    }

    fn view(&self, now: Instant) -> StateView {
        StateView {
            snapshot: Arc::clone(&self.snapshot),
            turn_remaining_ms: self
                .session
                .deadline
                .map(|deadline| deadline.saturating_duration_since(now).as_millis() as u64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::Checkpoints;

    fn request() -> Create {
        Create {
            opponent: "heuristic".into(),
            human_seat: 0,
        }
    }

    fn ticket(admission: Admission) -> Ticket {
        let Admission::Queued(ticket) = admission else {
            panic!("expected a ticket")
        };
        ticket
    }

    #[test]
    fn inactivity_archives_the_accepted_timeout_actions() {
        let mut config = serde_json::from_str::<Vec<_>>(
            r#"[{"id":"heuristic", "name":"Heuristic", "policy":{"kind":"heuristic"}}]"#,
        )
        .unwrap();
        let models = Checkpoints::load(std::path::Path::new("."), &mut config).unwrap();
        let registry = Registry::new(config, &models).unwrap();
        let mut matches = Matches::new(
            &registry,
            NonZeroUsize::MIN,
            NonZeroUsize::new(512).unwrap(),
        );
        let (archive, mut records) = mpsc::channel(1);
        matches.archive = Some(archive);
        let now = Instant::now();
        assert!(matches!(
            matches.open(request(), None, now),
            Ok(Admission::Created(_))
        ));
        let id = matches.entries.keys().next().unwrap().clone();

        matches.sweep(now + crate::matches::TURN_TIME);
        assert!(records.try_recv().is_err());
        let State::Active(active) = &matches.entries[&id].state else {
            panic!("expected active game")
        };
        let revision = active.session.revision();
        assert!(revision > 0);

        matches.sweep(now + INACTIVITY);
        let game = records.try_recv().unwrap();
        assert_eq!(game.id, id);
        assert_eq!(game.end.label(), "inactive");
        assert_eq!(game.moves.len(), 2 * revision);
        assert!(
            game.moves
                .as_chunks::<2>()
                .0
                .iter()
                .all(|action| action[0] & 0x80 != 0)
        );
        matches.sweep(now + INACTIVITY);
        assert!(records.try_recv().is_err());
    }

    #[test]
    fn admission_bounds_waiting_and_releases_expired_reservations() {
        let mut config: Vec<_> = serde_json::from_str(
            r#"[{
            "id":"heuristic", "name":"Heuristic", "policy":{"kind":"heuristic"}
        }]"#,
        )
        .unwrap();
        let models = Checkpoints::load(std::path::Path::new("."), &mut config).unwrap();
        let registry = Registry::new(config, &models).unwrap();
        let mut matches = Matches::new(
            &registry,
            NonZeroUsize::new(256).unwrap(),
            NonZeroUsize::MIN,
        );
        let now = Instant::now();

        for _ in 0..MAX_SEATS {
            assert!(matches!(
                matches.open(request(), None, now),
                Ok(Admission::Created(_))
            ));
        }
        let first = ticket(matches.open(request(), None, now).unwrap());
        let second = ticket(matches.open(request(), None, now).unwrap());
        assert_eq!(first.position, 1);
        assert_eq!(second.position, 2);

        for _ in 2..MAX_WAITING {
            assert!(matches!(
                matches.open(request(), None, now),
                Ok(Admission::Queued(_))
            ));
        }
        assert!(matches!(
            matches.open(request(), None, now),
            Err(Error::QueueFull)
        ));
        assert!(matches!(
            matches.claim(&first.ticket_id, &second.token, now),
            Err(Error::NotFound)
        ));
        assert!(matches!(
            matches.claim(&first.ticket_id, &first.token, now),
            Err(Error::Waiting)
        ));

        let (active_id, active_token) = matches
            .entries
            .iter()
            .find_map(|(id, entry)| {
                matches!(entry.state, State::Active(_)).then(|| (id.clone(), entry.token.clone()))
            })
            .unwrap();
        matches
            .delete(&active_id, &active_token, false, now)
            .unwrap();
        assert_eq!(
            matches
                .queue_status(&first.ticket_id, &first.token, now)
                .unwrap()
                .position,
            0
        );
        assert_eq!(
            matches
                .queue_status(&second.ticket_id, &second.token, now)
                .unwrap()
                .position,
            1
        );

        let later = now + RESERVATION;
        matches.sweep(later);
        assert!(matches!(
            matches.claim(&first.ticket_id, &first.token, later),
            Err(Error::NotFound)
        ));
        assert_eq!(
            matches
                .queue_status(&second.ticket_id, &second.token, later)
                .unwrap()
                .position,
            0
        );
        matches
            .claim(&second.ticket_id, &second.token, later)
            .unwrap();
        matches
            .claim(&second.ticket_id, &second.token, later)
            .unwrap();
        assert!(matches!(
            matches.delete(&second.ticket_id, &second.token, true, later),
            Err(Error::NotFound)
        ));

        matches.sweep(now + INACTIVITY);
        // The first 99 seats and unpolled tickets expired. The claimed seat
        // stays live and its completed timeout turn remains readable.
        assert_eq!(matches.entries.len(), 1);
        let state = matches
            .get(&second.ticket_id, &second.token, Some(0), now + INACTIVITY)
            .unwrap()
            .unwrap();
        assert_eq!(state.snapshot.revision, 1);
        assert_eq!(state.turn_remaining_ms, None);
        assert!(matches.has_seat());
    }
}
