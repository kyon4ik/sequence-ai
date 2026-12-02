use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::Duration,
};

use burn::tensor::Device;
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
            let game = create(&address, opponent, i % 2);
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
            assert_eq!(&current.body, state);

            game
        })
        .collect();

    let full = request(
        &address,
        "POST",
        "/api/matches",
        None,
        Some(&json!({"opponent":"heuristic"})),
    );
    assert_eq!(full.status, 503);
    assert_eq!(full.body["code"], "capacity_exhausted");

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
    assert_eq!(
        request(&address, "GET", &first_path, Some(token(first)), None).body,
        first["match"]
    );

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
    assert_eq!(accepted.body["revision"], 2);
    assert_eq!(stale.status, 409);
    assert_eq!(stale.body["code"], "stale_revision");
    assert_eq!(second.status, 200);
    assert_eq!(second.body["outcome"], json!({"kind":"action_limit"}));
    assert_eq!(second.body["current_player"], Value::Null);
    assert_eq!(second.body["legal_actions"], json!([]));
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
    for (opponent, seat) in [("spatial_global", 0), ("custom", 1)] {
        let game = create(&address, opponent, seat);
        assert_eq!(game["match"]["opponent"], opponent);
        assert_eq!(game["match"]["revision"], seat);
        let reply = request(
            &address,
            "POST",
            &format!("{}/actions", match_path(&game)),
            Some(token(&game)),
            Some(&movement(&game["match"])),
        );
        assert_eq!(reply.status, 200);
        assert_eq!(reply.body["revision"], seat + 2);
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

fn write_config(path: &Path, config: Value) {
    fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
}

fn command(path: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sequence-server"));
    command.arg("--config").arg(path);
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
    let mut server = Process(command(config).stdout(Stdio::piped()).spawn().unwrap());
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
    json!({"revision":state["revision"], "action":state["legal_actions"][0]})
}
