use std::{
    io::{self, Cursor, Read, Write},
    net::SocketAddr,
    thread,
};

use serde::{Serialize, de::DeserializeOwned};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::{
    Result,
    agents::Registry,
    matches::{Error, Matches},
};

const WORKERS: usize = 4;
const MAX_JSON_BYTES: usize = 4096;

pub fn serve<'a>(bind: SocketAddr, agents: &Registry<'a>, matches: &Matches<'a>) -> Result<()> {
    let server =
        Server::http(bind).map_err(|error| format!("could not bind to {bind}: {error}"))?;
    println!("Sequence server at http://{}", server.server_addr());
    io::stdout().flush()?;

    thread::scope(|scope| {
        for _ in 0..WORKERS {
            scope.spawn(|| {
                for mut request in server.incoming_requests() {
                    let response =
                        route(&mut request, agents, matches).unwrap_or_else(ApiError::response);
                    if let Err(error) = request.respond(response) {
                        eprintln!("could not send response: {error}");
                    }
                }
            });
        }
    });

    Ok(())
}

type Reply = Response<Cursor<Vec<u8>>>;
type ApiResult<T> = std::result::Result<T, ApiError>;

fn route<'a>(
    request: &mut Request,
    agents: &Registry<'a>,
    matches: &Matches<'a>,
) -> ApiResult<Reply> {
    let path = request.url().split('?').next().unwrap_or_default();
    match (request.method(), path) {
        (&Method::Get, "/api/agents") => return json(200, agents.list()),
        (&Method::Post, "/api/matches") => {
            let created = matches.create(agents, read_json(request)?)?;
            return json(201, &created);
        }
        (_, "/api/agents") => return Ok(method_not_allowed("GET")),
        (_, "/api/matches") => return Ok(method_not_allowed("POST")),
        _ => {}
    }

    let Some(path) = path.strip_prefix("/api/matches/") else {
        return Err(Error::NotFound.into());
    };
    let (id, actions) = match path.split_once('/') {
        Some((id, "actions")) => (id, true),
        None => (path, false),
        _ => return Err(Error::NotFound.into()),
    };
    if id.len() != 32 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Error::NotFound.into());
    }

    match (request.method(), actions) {
        (&Method::Get, false) => json(200, &matches.get(id, bearer_token(request)?)?),
        (&Method::Delete, false) => {
            matches.delete(id, bearer_token(request)?)?;
            Ok(response(204, Vec::new()))
        }
        (&Method::Post, true) => {
            let id = id.to_owned();
            let token = bearer_token(request)?.to_owned();
            let action = read_json(request)?;
            json(200, &matches.submit(&id, &token, action)?)
        }
        (_, true) => Ok(method_not_allowed("POST")),
        (_, false) => Ok(method_not_allowed("GET, DELETE")),
    }
}

fn bearer_token(request: &Request) -> ApiResult<&str> {
    let (scheme, token) = request
        .headers()
        .iter()
        .find(|header| header.field.equiv("Authorization"))
        .and_then(|header| header.value.as_str().split_once(' '))
        .ok_or(Error::NotFound)?;
    if !scheme.eq_ignore_ascii_case("bearer")
        || token.len() != 64
        || !token.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(Error::NotFound.into());
    }
    Ok(token)
}

fn read_json<T: DeserializeOwned>(request: &mut Request) -> ApiResult<T> {
    let is_json = request.headers().iter().any(|header| {
        header.field.equiv("Content-Type")
            && header
                .value
                .as_str()
                .split(';')
                .next()
                .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"))
    });
    if !is_json {
        return Err(ApiError::new(
            415,
            "unsupported_media_type",
            "Send application/json.",
        ));
    }

    let too_large = ApiError::new(413, "body_too_large", "Limit the JSON body to 4096 bytes.");
    if request
        .body_length()
        .is_some_and(|size| size > MAX_JSON_BYTES)
    {
        return Err(too_large);
    }

    let invalid = ApiError::new(
        400,
        "invalid_json",
        "The JSON body does not match the request schema.",
    );
    let mut body = Vec::new();
    request
        .as_reader()
        .take((MAX_JSON_BYTES + 1) as u64)
        .read_to_end(&mut body)
        .map_err(|_| invalid)?;
    if body.len() > MAX_JSON_BYTES {
        return Err(too_large);
    }
    serde_json::from_slice(&body).map_err(|_| invalid)
}

fn json(status: u16, payload: &(impl Serialize + ?Sized)) -> ApiResult<Reply> {
    let body = serde_json::to_vec(payload).map_err(|error| {
        eprintln!("could not encode response: {error}");
        Error::Internal
    })?;
    Ok(response(status, body))
}

fn response(status: u16, body: Vec<u8>) -> Reply {
    let reply = Response::from_data(body)
        .with_status_code(status)
        .with_header(header("Cache-Control", "no-store"));
    if status == 204 {
        reply
    } else {
        reply.with_header(header("Content-Type", "application/json"))
    }
}

fn method_not_allowed(allow: &str) -> Reply {
    ApiError::new(405, "method_not_allowed", "Use a supported HTTP method.")
        .response()
        .with_header(header("Allow", allow))
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name, value).expect("valid response header")
}

#[derive(Clone, Copy, Serialize)]
struct ApiError {
    #[serde(skip)]
    status: u16,
    code: &'static str,
    message: &'static str,
}

impl ApiError {
    const fn new(status: u16, code: &'static str, message: &'static str) -> Self {
        Self {
            status,
            code,
            message,
        }
    }

    fn response(self) -> Reply {
        response(
            self.status,
            serde_json::to_vec(&self).expect("serializable error"),
        )
    }
}

impl From<Error> for ApiError {
    fn from(error: Error) -> Self {
        match error {
            Error::UnknownOpponent => {
                Self::new(400, "unknown_opponent", "Choose a configured opponent.")
            }
            Error::InvalidSeat => Self::new(400, "invalid_seat", "Choose human seat 0 or 1."),
            Error::NotFound => Self::new(404, "not_found", "The resource is unavailable."),
            Error::StaleRevision => {
                Self::new(409, "stale_revision", "Fetch the latest match state.")
            }
            Error::Finished => Self::new(409, "match_finished", "The match has ended."),
            Error::IllegalAction => Self::new(
                422,
                "illegal_action",
                "Choose a legal action from the match state.",
            ),
            Error::Capacity => Self::new(
                503,
                "capacity_exhausted",
                "The server has reached its match capacity.",
            ),
            Error::Internal => Self::new(
                500,
                "internal_error",
                "The server could not complete the request.",
            ),
        }
    }
}
