#!/usr/bin/env bash
set -euo pipefail
umask 077

deploy_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=$(dirname -- "$deploy_dir")
state_file="$base/state/deployment.json"

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

[[ -z ${SSH_ORIGINAL_COMMAND:-} ]] || fail "Send the release manifest on stdin without an SSH command."
(( EUID != 0 )) || fail "Run this script as the dedicated rootless Docker user."
[[ ! -w /var/run/docker.sock ]] ||
    fail "Remove this account's access to the system Docker socket before deploying."
unset DOCKER_CONTEXT
export DOCKER_HOST="unix:///run/user/$EUID/docker.sock"
if ! docker info --format '{{.CgroupVersion}} {{.CgroupDriver}} {{json .SecurityOptions}}' |
    grep -q '^2 systemd .*"name=rootless"'; then
    fail "Sequence requires rootless Docker with systemd and cgroup v2."
fi
controllers="/sys/fs/cgroup/user.slice/user-$EUID.slice/user@$EUID.service/cgroup.controllers"
for controller in cpu memory pids; do
    grep -qw "$controller" "$controllers" || fail "Delegate the $controller cgroup controller to this user."
done

# The administrator owns site.env and the files in deploy/.
# shellcheck source=/dev/null
source "$base/site.env"
[[ ${PUBLIC_ORIGIN:-} =~ ^https://[a-zA-Z0-9.-]+(:[0-9]+)?$ ]] ||
    fail "PUBLIC_ORIGIN must be an HTTPS origin without a trailing slash."
[[ ${IMAGE_REPOSITORY:-} =~ ^ghcr\.io/[a-z0-9_.-]+/[a-z0-9_.-]+$ ]] ||
    fail "Set IMAGE_REPOSITORY to ghcr.io/owner/repository."

export PUBLIC_ORIGIN FRONTEND_SOCKET_DIR="$base/proxy"

exec 9>"$base/state/lock"
flock -n 9 || fail "Another Sequence deployment is running."

state='{"active":null,"previous":null,"pending":null}'
if [[ -f $state_file ]]; then
    state=$(cat -- "$state_file")
fi

save_state() {
    jq -ce "$@" <<< "$state" > "$state_file.tmp"
    mv -f -- "$state_file.tmp" "$state_file"
    state=$(cat -- "$state_file")
}

prune_images() {
    local keep images repository tag digest image containers result=0
    keep=$(jq -er '
        select(.active != null) | (.active, .previous, .pending) |
        select(. != null) | (.server, .frontend) |
        if type == "string" then . else error("Invalid deployment image reference") end
    ' <<< "$state") || return 1

    images=$(docker image ls --digests --no-trunc \
        --format '{{.Repository}} {{.Tag}} {{.Digest}}') || return 1
    while read -r repository tag digest; do
        case "$repository" in
            "$IMAGE_REPOSITORY-server"|"$IMAGE_REPOSITORY-frontend") ;;
            *) continue ;;
        esac
        [[ $tag == '<none>' && $digest =~ ^sha256:[0-9a-f]{64}$ ]] || continue

        image="$repository@$digest"
        if grep -Fxq -- "$image" <<< "$keep"; then
            continue
        fi

        containers=$(docker container ls --all --quiet --filter "ancestor=$image") || return 1
        [[ -z $containers ]] || continue

        docker image rm --no-prune "$image" || result=1
    done <<< "$images"
    return "$result"
}

validate_release() {
    jq -ce --arg repo "$IMAGE_REPOSITORY" '
        def image($prefix):
            type == "string" and startswith($prefix) and
            (ltrimstr($prefix) | test("^[0-9a-f]{64}$"));
        select(
            (.commit | type == "string" and test("^[0-9a-f]{40}$")) and
            (.config | type == "string" and test("^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")) and
            (.server | image($repo + "-server@sha256:")) and
            (.frontend | image($repo + "-frontend@sha256:"))
        ) | {commit, config, server, frontend}
    ' <<< "$1"
}

compose() {
    local release=$1
    shift
    local server frontend config
    server=$(jq -r .server <<< "$release") || return
    frontend=$(jq -r .frontend <<< "$release") || return
    config=$(jq -r .config <<< "$release") || return

    SERVER_IMAGE=$server FRONTEND_IMAGE=$frontend SERVER_CONFIG_DIR="$base/config/$config" \
        docker compose --env-file /dev/null --project-name sequence \
        -f "$deploy_dir/compose.yaml" "$@"
}

check_config() {
    local config
    config=$(jq -r .config <<< "$1") || return
    jq -e '.bind == "0.0.0.0:8080" and (.agents | type == "array" and length > 0)' \
        "$base/config/$config/server.json" > /dev/null ||
        fail "Config $config must have server.json with bind 0.0.0.0:8080 and at least one agent."
}

probe() {
    local config expected agents status
    config=$(jq -r .config <<< "$1") || return
    expected=$(jq -ce '[.agents[].id] | select(length > 0) | sort' \
        "$base/config/$config/server.json") || return
    local curl_options=(--fail --silent --show-error --connect-timeout 5 --max-time 10
        --retry 2 --retry-delay 2 --retry-all-errors)

    status=$(curl "${curl_options[@]}" -o /dev/null -w '%{http_code}' "$PUBLIC_ORIGIN/") || return
    [[ $status == 200 ]] || return 1
    agents=$(curl "${curl_options[@]}" "$PUBLIC_ORIGIN/api/agents") || return
    jq -e --argjson expected "$expected" \
        'type == "array" and (map(.id) | sort) == $expected' <<< "$agents" > /dev/null
}

restore() {
    local active=$1 failed=$2
    if [[ $active == null ]]; then
        compose "$failed" down
    else
        compose "$active" up --wait --wait-timeout 90 --pull missing &&
            probe "$active"
    fi
}

if [[ "$#:${1:-}" == 1:prune-images ]]; then
    prune_images || fail "Could not complete Sequence image cleanup."
    exit 0
fi

active=$(jq -c .active <<< "$state")
pending=$(jq -c .pending <<< "$state")
if [[ $pending != null ]]; then
    printf 'Recovering an interrupted deployment.\n' >&2
    restore "$active" "$pending" || fail "Recovery failed. Check Docker and Caddy before retrying."
    save_state '.pending = null'
fi

pull_policy=never
case "$#:${1:-}" in
    0:)
        manifest=$(LC_ALL=C timeout 15s head -c 4097) || fail "Timed out reading the release manifest."
        (( ${#manifest} < 4097 )) || fail "Release manifest exceeds 4096 bytes."
        release=$(jq -esc 'select(length == 1) | .[0]' <<< "$manifest") ||
            fail "Send one release manifest as JSON on stdin."
        ;;
    1:rollback)
        release=$(jq -ce '.previous | select(. != null)' <<< "$state") ||
            fail "There is no previous deployment."
        pull_policy=missing
        ;;
    *) fail "Usage: deploy.sh < release.json, deploy.sh rollback, or deploy.sh prune-images" ;;
esac

release=$(validate_release "$release") || fail "Invalid release manifest."
config=$(jq -r .config <<< "$release")
check_config "$release"
if [[ $active != null ]]; then
    check_config "$active"
    active_server=$(jq -r .server <<< "$active")
    active_frontend=$(jq -r .frontend <<< "$active")
    docker image inspect "$active_server" "$active_frontend" > /dev/null 2>&1 ||
        compose "$active" pull
fi

printf 'Deploying %s with config %s.\n' "$(jq -r .commit <<< "$release")" "$config"
if [[ $pull_policy == never ]]; then
    compose "$release" pull
fi
save_state --argjson release "$release" '.pending = $release'

if compose "$release" up --wait --wait-timeout 90 --pull "$pull_policy" && probe "$release"; then
    save_state '
        if .active != .pending then .previous = .active else . end |
        .active = .pending | .pending = null
    '
    printf 'Deployment is healthy at %s.\n' "$PUBLIC_ORIGIN"
    prune_images || printf 'Warning: Could not complete Sequence image cleanup.\n' >&2
    exit 0
fi

printf 'Deployment failed. Restoring the previous state.\n' >&2
compose "$release" logs --no-color --tail 80 >&2 || true
restore "$active" "$release" || fail "Rollback failed. The next deploy will retry recovery."
save_state '.pending = null'
fail "Previous state restored."
