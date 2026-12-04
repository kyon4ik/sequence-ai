use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use burn::tensor::Device;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use sequence_dqn::{
    model::{MoveHistory, Network},
    observation::Architecture,
};
use serde_json::{Value, json};

#[test]
fn configured_agents_play_over_http() {
    let dir = tempfile::tempdir().unwrap();
    let device = Device::flex();
    for (name, architecture) in [
        ("temperature.bpk", Architecture::Legacy),
        ("spatial.bpk", Architecture::SpatialGlobal),
    ] {
        let model = Network::new(&device, architecture, MoveHistory::Disabled);
        fs::write(dir.path().join(name), &*model.checkpoint().unwrap()).unwrap();
    }

    let config = dir.path().join("server.json");
    write_config(
        &config,
        json!({
            "bind": "127.0.0.1:0",
            "max_matches": 2,
            "action_limit": 3,
            "agents": [
                {"id":"heuristic", "name":"Heuristic", "policy":{"kind":"heuristic"}},
                {"id":"ismcts", "name":"ISMCTS", "policy":{
                    "kind":"ismcts", "checkpoint":"temperature.bpk",
                    "search":{"simulations":2, "depth":1}
                }},
                {"id":"spatial_global", "name":"Spatial Global", "policy":{
                    "kind":"greedy_dqn", "checkpoint":"spatial.bpk", "architecture":"spatial_global"
                }},
                {"id":"custom", "name":"Another checkpoint preset", "policy":{
                    "kind":"greedy_dqn", "checkpoint":"./temperature.bpk"
                }}
            ]
        }),
    );
    let (_server, address) = start(&config);
    let agents = request(&address, "GET", "/api/agents", None, None);
    assert_eq!(
        agents.body,
        json!([
            {"id":"heuristic","name":"Heuristic"},
            {"id":"ismcts","name":"ISMCTS"},
            {"id":"spatial_global","name":"Spatial Global"},
            {"id":"custom","name":"Another checkpoint preset"}
        ])
    );

    let games: Vec<_> = ["heuristic", "ismcts"]
        .into_iter()
        .enumerate()
        .map(|(i, opponent)| {
            let mut game = create(&address, opponent, i % 2);
            if i % 2 == 1 {
                assert_eq!(game["match"]["turn_remaining_ms"], Value::Null);
                game["match"] = settled(&address, &game);
            }
            assert_eq!(game["match"]["opponent"], opponent);
            let state = &game["match"];
            assert_eq!(state["revision"], i % 2);
            assert_eq!(state["current_player"], i % 2);
            assert_eq!(state["board"][1], "10♠");
            assert_eq!(state["hand"].as_array().unwrap().len(), 7);
            assert!(state.get("hands").is_none());
            assert!(state.get("token").is_none());
            assert!(state.get("shuffle_seed").is_none());
            assert!(state.get("policy_seed").is_none());

            let path = match_path(&game);
            let token = token(&game);
            let current = request(&address, "GET", &path, Some(token), None);
            assert_eq!(current.body["revision"], state["revision"]);
            assert!(current.body["turn_remaining_ms"].as_u64().unwrap() <= 30_000);

            game
        })
        .collect();

    let queue_token = "a".repeat(64);
    let join = json!({"opponent":"heuristic"});
    let full = request(
        &address,
        "POST",
        "/api/matches",
        Some(&queue_token),
        Some(&join),
    );
    assert_eq!(full.status, 202);
    assert_eq!(full.body["position"], 1);
    let retried = request(
        &address,
        "POST",
        "/api/matches",
        Some(&queue_token),
        Some(&join),
    );
    assert_eq!(retried.status, 202);
    assert_eq!(retried.body, full.body);
    let queued_path = format!("/api/queue/{}", full.body["ticket_id"].as_str().unwrap());

    let first = &games[0];
    let other = &games[1];
    let first_path = match_path(first);
    let actions = format!("{first_path}/actions");
    let legal = movement(&first["match"]);
    for (method, path, body) in [
        ("GET", first_path.as_str(), None),
        ("POST", actions.as_str(), Some(&legal)),
        ("DELETE", first_path.as_str(), None),
    ] {
        for credential in [None, Some(token(other))] {
            assert_eq!(
                request(&address, method, path, credential, body).status,
                404
            );
        }
    }

    let illegal = json!({"revision":0,"action":{"kind":"pass"}});
    assert_eq!(
        request(
            &address,
            "POST",
            &actions,
            Some(token(first)),
            Some(&illegal)
        )
        .status,
        422
    );
    let unchanged = request(
        &address,
        "GET",
        &format!("{first_path}?since=0"),
        Some(token(first)),
        None,
    );
    assert_eq!(unchanged.status, 204);

    let replies = thread::scope(|scope| {
        let one =
            scope.spawn(|| request(&address, "POST", &actions, Some(token(first)), Some(&legal)));
        let retry =
            scope.spawn(|| request(&address, "POST", &actions, Some(token(first)), Some(&legal)));
        let second = scope.spawn(|| {
            request(
                &address,
                "POST",
                &format!("{}/actions", match_path(other)),
                Some(token(other)),
                Some(&movement(&other["match"])),
            )
        });
        [
            one.join().unwrap(),
            retry.join().unwrap(),
            second.join().unwrap(),
        ]
    });
    let [one, retry, second] = replies;
    let (accepted, stale) = if one.status == 200 {
        (one, retry)
    } else {
        (retry, one)
    };
    assert_eq!(accepted.status, 200);
    assert_eq!(accepted.body["revision"], 1);
    assert_eq!(accepted.body["current_player"], 1);
    assert_eq!(stale.status, 409);
    assert_eq!(stale.body["code"], "stale_revision");
    assert_eq!(second.status, 200);
    assert_eq!(second.body["revision"], 2);
    let finished_state = settled(&address, other);
    assert_eq!(finished_state["outcome"], json!({"kind":"action_limit"}));
    assert_eq!(finished_state["current_player"], Value::Null);
    assert_eq!(finished_state["legal_actions"], json!([]));
    let promoted = request(&address, "GET", &queued_path, Some(&queue_token), None);
    assert_eq!(promoted.body["position"], 0);
    let finished = request(
        &address,
        "POST",
        &format!("{}/actions", match_path(other)),
        Some(token(other)),
        Some(&json!({"revision":3,"action":{"kind":"pass"}})),
    );
    assert_eq!(finished.status, 409);
    assert_eq!(finished.body["code"], "match_finished");

    for game in &games {
        assert_eq!(
            request(
                &address,
                "DELETE",
                &match_path(game),
                Some(token(game)),
                None
            )
            .status,
            204
        );
        assert_eq!(
            request(&address, "GET", &match_path(game), Some(token(game)), None).status,
            404
        );
    }
    let (claim, cancel) = thread::scope(|scope| {
        let claim =
            scope.spawn(|| request(&address, "POST", &queued_path, Some(&queue_token), None));
        let cancel =
            scope.spawn(|| request(&address, "DELETE", &queued_path, Some(&queue_token), None));
        (claim.join().unwrap(), cancel.join().unwrap())
    });
    assert!(matches!(
        (claim.status, cancel.status),
        (200, 404) | (404, 204)
    ));
    if claim.status == 200 {
        let retry = request(&address, "POST", &queued_path, Some(&queue_token), None);
        assert_eq!(retry.body["match"]["id"], claim.body["match"]["id"]);
        assert_eq!(
            request(
                &address,
                "DELETE",
                &match_path(&claim.body),
                Some(&queue_token),
                None
            )
            .status,
            204
        );
    }
    for (opponent, seat) in [("spatial_global", 0), ("custom", 1)] {
        let mut game = create(&address, opponent, seat);
        assert_eq!(game["match"]["opponent"], opponent);
        game["match"] = settled(&address, &game);
        assert_eq!(game["match"]["revision"], seat);
        let reply = request(
            &address,
            "POST",
            &format!("{}/actions", match_path(&game)),
            Some(token(&game)),
            Some(&movement(&game["match"])),
        );
        assert_eq!(reply.status, 200);
        assert_eq!(reply.body["revision"], seat + 1);
        assert_eq!(settled(&address, &game)["revision"], seat + 2);
    }
}

#[test]
fn invalid_agent_configs_fail_before_binding() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("server.json");
    let checkpoint = Network::new(&Device::flex(), Architecture::Legacy, MoveHistory::Disabled);
    fs::write(
        dir.path().join("legacy.bpk"),
        &*checkpoint.checkpoint().unwrap(),
    )
    .unwrap();

    let agent = json!({"id":"example","name":"Example","policy":{"kind":"heuristic"}});
    for (agents, expected) in [
        (json!([agent, agent]), "duplicate agent ID"),
        (
            json!([{"id":"missing","name":"Missing","policy":{
                "kind":"greedy_dqn", "checkpoint":"missing.bpk"
            }}]),
            "could not locate",
        ),
        (
            json!([{"id":"wrong","name":"Wrong","policy":{
                "kind":"greedy_dqn", "checkpoint":"legacy.bpk","architecture":"spatial_global"
            }}]),
            "expected SpatialGlobal",
        ),
    ] {
        write_config(&config, json!({"agents": agents}));
        let run = command(&config).output().unwrap();
        assert!(!run.status.success());
        assert!(run.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(stderr.contains(expected), "{stderr}");
    }
}

#[test]
fn archives_ended_games_without_recording_queue_tickets_or_credentials() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("server.json");
    let database = dir.path().join("games.sqlite3");
    let logs = dir.path().join("server.log");
    write_archive_config(&config);
    let mut server = command(&config);
    server.env("SEQUENCE_DATABASE_PATH", &database);
    server.stderr(fs::File::create(&logs).unwrap());
    let (_server, address) = start_command(server);

    let finished = create(&address, "heuristic", 0);
    let queue = request(
        &address,
        "POST",
        "/api/matches",
        None,
        Some(&json!({"opponent":"heuristic"})),
    );
    assert_eq!(queue.status, 202);
    let ticket = queue.body["ticket_id"].as_str().unwrap();
    let ticket_token = token(&queue.body);
    assert_eq!(
        request(
            &address,
            "DELETE",
            &format!("/api/queue/{ticket}"),
            Some(ticket_token),
            None
        )
        .status,
        204
    );

    let mut state = finished["match"].clone();
    while state["outcome"].is_null() {
        submit_movement(&address, &finished, &state);
        state = settled(&address, &finished);
    }
    assert_eq!(state["outcome"], json!({"kind":"action_limit"}));
    delete_game(&address, &finished);

    let quit = create(&address, "heuristic", 0);
    submit_movement(&address, &quit, &quit["match"]);
    delete_game(&address, &quit);

    let db = Connection::open(&database).unwrap();
    let finished_row = eventually(|| archived_game(&db, &finished));
    assert_eq!(finished_row, ("action_limit".to_owned(), 4, 8));
    let (reason, actions, bytes) = eventually(|| archived_game(&db, &quit));
    assert_eq!(reason, "quit");
    assert!((1..4).contains(&actions));
    assert_eq!(bytes, 2 * actions);
    let count: i64 = db
        .query_row("SELECT count(*) FROM games", [], |row| row.get(0))
        .unwrap();
    assert_eq!(count, 2);

    let logs = fs::read_to_string(&logs).unwrap();
    assert!(logs.contains("game started") && logs.contains("game ended"));
    for secret in [token(&finished), token(&quit), ticket_token] {
        assert!(!logs.contains(secret));
    }
}

#[test]
fn archive_write_failure_keeps_play_available_and_shutdown_drains_the_queue() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("server.json");
    let database = dir.path().join("games.sqlite3");
    let logs = dir.path().join("server.log");
    write_archive_config(&config);
    let mut server = command(&config);
    server.arg("--database").arg(&database);
    server.stderr(fs::File::create(&logs).unwrap());
    let (mut server, address) = start_command(server);

    let mut db = Connection::open(&database).unwrap();
    let write_lock = db
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .unwrap();
    let unsaved = create(&address, "heuristic", 0);
    delete_game(&address, &unsaved);
    let saved = create(&address, "heuristic", 0);
    let unsaved_id = unsaved["match"]["id"].as_str().unwrap();
    eventually(|| {
        fs::read_to_string(&logs)
            .unwrap()
            .lines()
            .any(|line| line.contains("could not save game") && line.contains(unsaved_id))
            .then_some(())
    });
    assert!(archived_game(&write_lock, &unsaved).is_none());
    write_lock.rollback().unwrap();
    delete_game(&address, &saved);
    assert_eq!(
        eventually(|| archived_game(&db, &saved)),
        ("quit".to_owned(), 0, 0)
    );

    #[cfg(unix)]
    {
        let pending = create(&address, "heuristic", 0);
        let write_lock = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .unwrap();
        delete_game(&address, &pending);
        assert!(
            Command::new("kill")
                .args(["-TERM", &server.0.id().to_string()])
                .status()
                .unwrap()
                .success()
        );
        eventually(|| {
            fs::read_to_string(&logs)
                .unwrap()
                .contains("shutting down server")
                .then_some(())
        });
        write_lock.rollback().unwrap();
        assert!(server.0.wait().unwrap().success());
        assert_eq!(
            archived_game(&db, &pending),
            Some(("quit".to_owned(), 0, 0))
        );
    }
}

#[test]
fn bad_archive_config_fails_before_binding() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("server.json");
    write_archive_config(&config);
    let missing = dir.path().join("missing/games.sqlite3");
    let run = command(&config)
        .arg("--database")
        .arg(&missing)
        .output()
        .unwrap();
    assert!(!run.status.success());
    assert!(run.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("could not open game archive"), "{stderr}");
    assert!(stderr.contains(&*missing.to_string_lossy()), "{stderr}");
}

fn write_archive_config(path: &Path) {
    write_config(
        path,
        json!({
            "bind": "127.0.0.1:0",
            "max_matches": 1,
            "action_limit": 4,
            "agents": [{"id":"heuristic", "name":"Heuristic", "policy":{"kind":"heuristic"}}]
        }),
    );
}

fn archived_game(db: &Connection, game: &Value) -> Option<(String, i64, i64)> {
    let id = game["match"]["id"].as_str().unwrap();
    db.query_row(
        "SELECT end_reason, action_count, length(moves) FROM games WHERE id = ?",
        [id],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )
    .optional()
    .unwrap()
}

fn eventually<T>(mut check: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(value) = check() {
            return value;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for archive operation"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn submit_movement(address: &str, game: &Value, state: &Value) {
    let path = format!("{}/actions", match_path(game));
    let reply = request(
        address,
        "POST",
        &path,
        Some(token(game)),
        Some(&movement(state)),
    );
    assert_eq!(reply.status, 200, "{}", reply.body);
}

fn delete_game(address: &str, game: &Value) {
    let reply = request(
        address,
        "DELETE",
        &match_path(game),
        Some(token(game)),
        None,
    );
    assert_eq!(reply.status, 204, "{}", reply.body);
}

fn write_config(path: &Path, config: Value) {
    fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
}

fn command(path: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sequence-server"));
    command
        .arg("--config")
        .arg(path)
        .env_remove("SEQUENCE_DATABASE_PATH")
        .env_remove("RUST_LOG");
    command
}

struct Process(Child);

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start(config: &Path) -> (Process, String) {
    start_command(command(config))
}

fn start_command(mut command: Command) -> (Process, String) {
    let mut server = Process(command.stdout(Stdio::piped()).spawn().unwrap());
    let mut startup = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut startup)
        .unwrap();
    let address = startup
        .trim_end()
        .strip_prefix("Sequence server at http://")
        .unwrap()
        .to_owned();
    (server, address)
}

struct Reply {
    status: u16,
    body: Value,
}

fn request(
    address: &str,
    method: &str,
    path: &str,
    token: Option<&str>,
    body: Option<&Value>,
) -> Reply {
    let mut stream = TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n"
    )
    .unwrap();
    if let Some(token) = token {
        write!(stream, "Authorization: Bearer {token}\r\n").unwrap();
    }
    if let Some(body) = body {
        let body = body.to_string();
        write!(
            stream,
            "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    } else {
        stream.write_all(b"\r\n").unwrap();
    }

    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let (headers, body) = response.split_once("\r\n\r\n").unwrap();
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_str(body).unwrap()
    };
    Reply { status, body }
}

fn create(address: &str, opponent: &str, seat: usize) -> Value {
    let reply = request(
        address,
        "POST",
        "/api/matches",
        None,
        Some(&json!({"opponent":opponent, "human_seat":seat})),
    );
    assert_eq!(reply.status, 201, "{}", reply.body);
    reply.body
}

fn match_path(game: &Value) -> String {
    format!("/api/matches/{}", game["match"]["id"].as_str().unwrap())
}

fn token(game: &Value) -> &str {
    game["token"].as_str().unwrap()
}

fn movement(state: &Value) -> Value {
    let actions = state["legal_actions"].as_array().unwrap();
    let action = actions
        .iter()
        .find(|action| action["kind"] != "exchange")
        .unwrap_or(&actions[0]);
    json!({"revision":state["revision"], "action":action})
}

fn settled(address: &str, game: &Value) -> Value {
    let end = Instant::now() + Duration::from_secs(5);
    loop {
        let reply = request(address, "GET", &match_path(game), Some(token(game)), None);
        assert_eq!(reply.status, 200);
        if !reply.body["outcome"].is_null()
            || reply.body["current_player"] == reply.body["human_seat"]
        {
            return reply.body;
        }
        assert!(Instant::now() < end, "opponent turn did not finish");
        thread::sleep(Duration::from_millis(5));
    }
}
