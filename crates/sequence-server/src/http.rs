use std::{
    io::{self, Write},
    net::SocketAddr,
    sync::Arc,
    time::Duration,
};

use axum::{
    Json, Router,
    body::{Body, Bytes, to_bytes},
    extract::{Path, Query, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use hyper::server::conn::http1;
use hyper_util::{
    rt::{TokioIo, TokioTimer},
    service::TowerToHyperService,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tokio::{net::TcpListener, sync::Semaphore, time::timeout};

use crate::{
    Result,
    admission::{Admission, Command, Matches, Requests},
    agents::Registry,
    archive::Archive,
    matches::Error,
};

const MAX_CONNECTIONS: usize = 256;
const MAX_JSON_BYTES: usize = 4096;
const HEADER_TIMEOUT: Duration = Duration::from_secs(5);
const BODY_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
struct App {
    requests: Requests,
    agents_json: Bytes,
}

pub fn serve(
    bind: SocketAddr,
    agents: &Registry<'_>,
    matches: Matches<'_, '_>,
    archive: Option<Archive>,
) -> Result<()> {
    let agents_json = Bytes::from(serde_json::to_vec(agents.list())?);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    matches.run(&runtime, archive, async move |requests| {
        let app = App {
            requests,
            agents_json,
        };
        let router = Router::new()
            .route("/api/agents", get(list_agents))
            .route("/api/matches", post(open))
            .route("/api/matches/{id}", get(snapshot).delete(delete))
            .route("/api/matches/{id}/actions", post(submit))
            .route(
                "/api/queue/{id}",
                get(queue_status).post(claim).delete(cancel),
            )
            .fallback(|| async { ApiError::from(Error::NotFound) })
            .method_not_allowed_fallback(method_not_allowed)
            .layer(middleware::map_response(no_store))
            .with_state(app);
        let listener = TcpListener::bind(bind).await.map_err(|error| {
            io::Error::new(error.kind(), format!("could not bind to {bind}: {error}"))
        })?;
        #[cfg(unix)]
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        println!("Sequence server at http://{}", listener.local_addr()?);
        io::stdout().flush()?;

        let shutdown = async {
            #[cfg(unix)]
            tokio::select! {
                result = tokio::signal::ctrl_c() => result,
                _ = terminate.recv() => Ok(()),
            }
            #[cfg(not(unix))]
            tokio::signal::ctrl_c().await
        };
        tokio::select! {
            result = shutdown => {
                tracing::info!("shutting down server");
                result
            }
            result = serve_connections(listener, router) => result,
        }
    })?;
    Ok(())
}

async fn serve_connections(listener: TcpListener, router: Router) -> io::Result<()> {
    let connections = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    loop {
        let permit = connections
            .clone()
            .acquire_owned()
            .await
            .expect("connection limit is open");
        let (stream, _) = listener.accept().await?;
        let service = TowerToHyperService::new(router.clone());
        tokio::spawn(async move {
            let _permit = permit;
            let _ = stream.set_nodelay(true);
            let _ = http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(HEADER_TIMEOUT)
                .max_headers(32)
                .max_buf_size(16 * 1024)
                .serve_connection(TokioIo::new(stream), service)
                .await;
        });
    }
}

type ApiResult<T> = std::result::Result<T, ApiError>;

async fn list_agents(State(app): State<App>) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/json")],
        app.agents_json,
    )
}

async fn open(State(app): State<App>, request: Request) -> ApiResult<Response> {
    let token = if request.headers().contains_key(header::AUTHORIZATION) {
        Some(bearer(request.headers())?)
    } else {
        None
    };
    let create = read_json(request).await?;
    let reply = app
        .requests
        .send(|reply| Command::Open(create, token, reply))
        .await?;
    Ok(match reply {
        Admission::Created(created) => (StatusCode::CREATED, Json(created)).into_response(),
        Admission::Queued(ticket) => (StatusCode::ACCEPTED, Json(ticket)).into_response(),
    })
}

#[derive(Deserialize)]
struct SnapshotQuery {
    since: Option<usize>,
}

async fn snapshot(
    State(app): State<App>,
    Path(id): Path<String>,
    Query(query): Query<SnapshotQuery>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let token = credentials(&id, &headers)?;
    let state = app
        .requests
        .send(|reply| Command::Get(id, token, query.since, reply))
        .await?;
    Ok(match state {
        Some(state) => Json(state).into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    })
}

async fn submit(
    State(app): State<App>,
    Path(id): Path<String>,
    request: Request,
) -> ApiResult<Response> {
    let token = credentials(&id, request.headers())?;
    let submit = read_json(request).await?;
    let state = app
        .requests
        .send(|reply| Command::Submit(id, token, submit, reply))
        .await?;
    Ok(Json(state).into_response())
}

async fn delete(
    State(app): State<App>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> ApiResult<StatusCode> {
    let token = credentials(&id, &headers)?;
    app.requests
        .send(|reply| Command::Delete(id, token, reply))
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn queue_status(
    State(app): State<App>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let token = credentials(&id, &headers)?;
    let status = app
        .requests
        .send(|reply| Command::QueueStatus(id, token, reply))
        .await?;
    Ok(Json(status).into_response())
}

async fn claim(
    State(app): State<App>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let token = credentials(&id, &headers)?;
    let match_created = app
        .requests
        .send(|reply| Command::Claim(id, token, reply))
        .await?;
    Ok(Json(match_created).into_response())
}

async fn cancel(
    State(app): State<App>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> ApiResult<StatusCode> {
    let token = credentials(&id, &headers)?;
    app.requests
        .send(|reply| Command::Cancel(id, token, reply))
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

fn credentials(id: &str, headers: &HeaderMap) -> ApiResult<String> {
    if id.len() != 32 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Error::NotFound.into());
    }
    bearer(headers)
}

fn bearer(headers: &HeaderMap) -> ApiResult<String> {
    let (scheme, token) = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok()?.split_once(' '))
        .ok_or(Error::NotFound)?;
    if !scheme.eq_ignore_ascii_case("bearer")
        || token.len() != 64
        || !token.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(Error::NotFound.into());
    }
    Ok(token.to_ascii_lowercase())
}

async fn read_json<T: DeserializeOwned>(request: Request) -> ApiResult<T> {
    let is_json = request
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| {
            value
                .to_str()
                .ok()
                .and_then(|value| value.split(';').next())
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
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok()?.parse::<usize>().ok())
        .is_some_and(|size| size > MAX_JSON_BYTES)
    {
        return Err(too_large);
    }

    let invalid = ApiError::new(
        400,
        "invalid_json",
        "The JSON body does not match the request schema.",
    );
    let body = timeout(BODY_TIMEOUT, to_bytes(request.into_body(), MAX_JSON_BYTES))
        .await
        .map_err(|_| ApiError::new(408, "body_timeout", "The request body took too long."))?
        .map_err(|error| {
            use std::error::Error as _;
            if error
                .source()
                .is_some_and(|source| source.is::<http_body_util::LengthLimitError>())
            {
                too_large
            } else {
                invalid
            }
        })?;
    serde_json::from_slice(&body).map_err(|_| invalid)
}

async fn no_store(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

async fn method_not_allowed() -> ApiError {
    ApiError::new(405, "method_not_allowed", "Use a supported HTTP method.")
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
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response<Body> {
        let status = StatusCode::from_u16(self.status).expect("valid API status");
        let mut response = (status, Json(self)).into_response();
        if status == StatusCode::SERVICE_UNAVAILABLE {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        }
        response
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
            Error::TurnExpired => Self::new(409, "turn_expired", "Your turn ran out of time."),
            Error::AiTurn => Self::new(409, "opponent_turn", "The opponent is still playing."),
            Error::Waiting => Self::new(409, "waiting", "Your seat is not ready yet."),
            Error::Finished => Self::new(409, "match_finished", "The match has ended."),
            Error::IllegalAction => Self::new(
                422,
                "illegal_action",
                "Choose a legal action from the match state.",
            ),
            Error::QueueFull => Self::new(
                503,
                "queue_full",
                "The waiting queue is full. Try again shortly.",
            ),
            Error::Busy => Self::new(
                503,
                "server_busy",
                "The game server is busy. Try again shortly.",
            ),
            Error::Internal => Self::new(
                500,
                "internal_error",
                "The server could not complete the request.",
            ),
        }
    }
}
