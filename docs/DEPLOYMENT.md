# Deploy Sequence AI to a VPS

GitHub Actions checks each pull request. A successful push to `main` publishes the two images to GHCR, runs them together, and saves a release manifest containing both image digests. The **Deploy production** workflow promotes a selected CI run. The deploy script checks the containers and the public HTTPS endpoints before marking a release active. It restores the previous release if deployment fails.

Sequence uses a dedicated rootless Docker daemon on a Linux VPS with systemd, cgroup v2 and Docker Compose with `up --wait`. Caddy stays in the existing rootful stack and connects to the frontend over a Unix socket. The examples assume Docker Engine from Docker's Debian or Ubuntu apt repository and a Caddy container that runs as root. Use Bash for the command blocks. On your workstation, install GitHub CLI and run `gh auth login`.

## 1. Install Sequence's rootless Docker daemon

Set these values on your workstation. Point the public hostname's DNS records at the VPS and allow inbound ports 80 and 443 for Caddy. GitHub-hosted runners need to reach the configured SSH port.

```bash
REPO=kyon4ik/sequence-ai
VPS=vps.example.com
ADMIN=your-vps-admin
SSH_PORT=22
DEPLOY_KEY="$HOME/.ssh/sequence-actions"

install -d -m 0700 "$HOME/.ssh"
ssh-keygen -t ed25519 -N '' -C 'sequence GitHub Actions' -f "$DEPLOY_KEY"
ssh -p "$SSH_PORT" "$ADMIN@$VPS" 'mkdir -p ~/sequence-bootstrap'
scp -P "$SSH_PORT" \
  deploy/deploy.sh deploy/compose.yaml deploy/server.heuristic.json \
  deploy/site.env.example "$DEPLOY_KEY.pub" "$ADMIN@${VPS}:sequence-bootstrap/"
ssh -p "$SSH_PORT" "$ADMIN@$VPS"
```

Run the following on the VPS. Check the apt proposal before installing so you can schedule any Docker Engine upgrade separately. If you already added the Sequence account to the `docker` group, remove it before using the workflow. The account needs its own subordinate UID and GID ranges of at least 65,536 IDs each. On Debian and Ubuntu, `useradd` usually allocates those ranges automatically. Check the listed ranges and have your administrator allocate any that are missing. [Docker rootless setup](https://docs.docker.com/engine/security/rootless/)

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends ca-certificates curl jq util-linux uidmap \
  dbus-user-session slirp4netns docker-ce-rootless-extras
uname -m

id sequence-deploy >/dev/null 2>&1 || sudo useradd -m -s /bin/bash sequence-deploy
if id -nG sequence-deploy | grep -qw docker; then
  sudo gpasswd -d sequence-deploy docker
fi
grep '^sequence-deploy:' /etc/subuid /etc/subgid
SEQUENCE_UID=$(id -u sequence-deploy)
SEQUENCE_RUNTIME="/run/user/$SEQUENCE_UID"

sudo install -d -m 0755 "/etc/systemd/system/user@$SEQUENCE_UID.service.d"
printf '[Service]\nDelegate=cpu memory pids\n' | sudo tee \
  "/etc/systemd/system/user@$SEQUENCE_UID.service.d/sequence.conf" >/dev/null
sudo systemctl daemon-reload
sudo loginctl enable-linger sequence-deploy
sudo systemctl restart "user@$SEQUENCE_UID.service"
cat "/sys/fs/cgroup/user.slice/user-$SEQUENCE_UID.slice/user@$SEQUENCE_UID.service/cgroup.controllers"

sudo -H -u sequence-deploy env XDG_RUNTIME_DIR="$SEQUENCE_RUNTIME" \
  DBUS_SESSION_BUS_ADDRESS="unix:path=$SEQUENCE_RUNTIME/bus" \
  dockerd-rootless-setuptool.sh install --force

sequence_docker() {
  sudo -H -u sequence-deploy docker --host "unix://$SEQUENCE_RUNTIME/docker.sock" "$@"
}
sequence_docker info --format '{{.CgroupVersion}} {{.CgroupDriver}} {{json .SecurityOptions}}'
sequence_docker compose version
sudo -u sequence-deploy test ! -w /var/run/docker.sock
```

Confirm the delegated controllers include `cpu`, `memory` and `pids`. Docker should show cgroup version `2`, the `systemd` driver and `name=rootless`. The final command should succeed. The rootless install's `--force` allows the existing Docker daemon to keep running. [Rootless resource limits](https://docs.docker.com/engine/security/rootless/tips/#limiting-resources)

Install the deployment files and the restricted key.

```bash
sudo install -d -m 0755 /opt/sequence/{deploy,config/heuristic-v1}
sudo install -d -m 0700 -o sequence-deploy -g sequence-deploy /opt/sequence/{state,proxy}
cd ~/sequence-bootstrap
sudo install -m 0755 deploy.sh /opt/sequence/deploy/
sudo install -m 0644 compose.yaml /opt/sequence/deploy/
sudo install -m 0644 server.heuristic.json /opt/sequence/config/heuristic-v1/server.json
sudo install -m 0644 site.env.example /opt/sequence/site.env

sudo install -d -m 0700 -o sequence-deploy -g sequence-deploy /home/sequence-deploy/.ssh
printf 'restrict,command="/opt/sequence/deploy/deploy.sh" %s\n' \
  "$(cat sequence-actions.pub)" |
  sudo install -m 0600 -o sequence-deploy -g sequence-deploy /dev/stdin \
    /home/sequence-deploy/.ssh/authorized_keys
sudoedit /opt/sequence/site.env
sudo sshd -T | grep -E '^(passwordauthentication|kbdinteractiveauthentication) '
```

Set `PUBLIC_ORIGIN` to your HTTPS site with no trailing slash and `IMAGE_REPOSITORY` to `ghcr.io/<lowercase-owner>/<lowercase-repo>`. Keep `site.env`, the Compose files and versioned server configs owned by the administrator. For key-only SSH, confirm both SSH settings report `no` and check any applicable `Match` blocks before enabling the deployment workflow.

For private GHCR packages, use a GitHub classic personal access token with `read:packages` from an account with access to both packages. The following prompt keeps the token out of shell history.

```bash
read -rsp 'GHCR token: ' SEQUENCE_GHCR_TOKEN
printf '\n'
printf '%s' "$SEQUENCE_GHCR_TOKEN" |
  sequence_docker login ghcr.io -u YOUR_GITHUB_USERNAME --password-stdin
unset SEQUENCE_GHCR_TOKEN
```

## 2. Link the existing Caddy container to Sequence

In `/srv/vaultwarden/compose.yaml`, append the read-only mount below to the existing Caddy service's volume list. Keep its current volumes and networks. Mount the directory so Caddy can find the new socket each time the frontend restarts. If Caddy uses a custom user or user namespace, verify its mapped user can traverse the directory and connect to the socket. Keep Docker API sockets out of the Caddy container.

```yaml
services:
  caddy:
    volumes:
      - /opt/sequence/proxy:/run/sequence-proxy:ro
```

Add a Caddyfile site block for the app.

```caddyfile
sequence.example.com {
    reverse_proxy unix//run/sequence-proxy/frontend.sock
}
```

Validate the Compose and Caddy configs, then apply the mount to Caddy. Expect a brief HTTPS interruption while Compose recreates Caddy. Substitute its service name and Caddyfile path if your stack uses different values. [Caddy proxy upstreams](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy#upstream-addresses)

```bash
cd /srv/vaultwarden
sudo docker compose config --quiet
sudo docker compose run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
sudo docker compose up -d --no-deps --pull never caddy
```

Sequence's private Docker network carries traffic between SvelteKit and Rust. Both services use resource limits for CPU, memory and process count. Start with a small number of concurrent matches and measure ISMCTS latency and memory before raising the limits. Train models elsewhere and upload the resulting checkpoints.

## 3. Configure GitHub Actions and deploy

In the repository's **Settings → Environments**, create `production`. Under deployment branches and tags, select **Selected branches and tags** and allow the branch `main`. Add a required reviewer and prevent self-review if your plan supports those controls and you have a second reviewer. Keep the deploy key and pinned host key in this environment. If you configured them as repository secrets with the earlier guide, remove the repository-level copies and rotate the deploy key if it was exposed. [GitHub deployment environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)

Run these commands on your workstation using the variables from step 1. Retrieve the VPS host key over your established administrator SSH connection. For a custom SSH setup, use the host public key configured in `sshd`.

```bash
VPS_ARCH=$(ssh -p "$SSH_PORT" "$ADMIN@$VPS" uname -m)
case "$VPS_ARCH" in
  x86_64) VPS_PLATFORM=linux/amd64 ;;
  aarch64|arm64) VPS_PLATFORM=linux/arm64 ;;
  *) printf 'Unsupported VPS architecture: %s\n' "$VPS_ARCH" >&2; exit 1 ;;
esac
gh variable set SEQUENCE_PLATFORM -R "$REPO" --body "$VPS_PLATFORM"
gh variable set DEPLOY_HOST -R "$REPO" --body "$VPS"
gh variable set DEPLOY_PORT -R "$REPO" --body "$SSH_PORT"
gh secret set DEPLOY_SSH_KEY -R "$REPO" --env production < "$DEPLOY_KEY"

VPS_HOST_KEY=$(ssh -p "$SSH_PORT" "$ADMIN@$VPS" 'cat /etc/ssh/ssh_host_ed25519_key.pub')
VPS_KNOWN_HOST=$VPS
if [ "$SSH_PORT" != 22 ]; then VPS_KNOWN_HOST="[$VPS]:$SSH_PORT"; fi
printf '%s %s\n' "$VPS_KNOWN_HOST" "$VPS_HOST_KEY" |
  gh secret set DEPLOY_KNOWN_HOSTS -R "$REPO" --env production
```

Commit these changes and merge them into `main`. In GitHub, protect `main` and require the `rust`, `frontend`, and `deployment-config` checks for pull requests. After the first successful publish, promote its run ID. The commands below select the most recent successful push run for deployment. Select the new **Deploy production** run when prompted by `gh run watch`.

```bash
RUN_ID=$(gh run list -R "$REPO" --workflow ci.yml --branch main --event push \
  --status success --limit 1 --json databaseId --jq '.[0].databaseId')
gh workflow run deploy.yml -R "$REPO" --ref main -f run_id="$RUN_ID" -f config=heuristic-v1
gh run watch -R "$REPO" --exit-status
curl -fsS https://sequence.example.com/api/agents
```

## 4. Deploy the trained opponents

`heuristic-v1` works with the checked-in files. For ISMCTS and Spatial Global, run this from the repository root on your experiment machine. `CHECKPOINTS` holds the source paths listed in `server.example.json`, one per line. The block copies those files and writes the matching container-relative paths to the staged `server.json`.

```bash
MODEL_CONFIG=$(mktemp -d)
CHECKPOINTS=$(jq -er '.agents[].policy.checkpoint // empty' server.example.json)
(
  set -e
  : "${MODEL_CONFIG:?}" "${CHECKPOINTS:?}"
  mkdir -p "$MODEL_CONFIG/checkpoints"
  while IFS= read -r checkpoint; do
    cp -- "$checkpoint" "$MODEL_CONFIG/checkpoints/"
  done <<< "$CHECKPOINTS"
  jq '(.agents[].policy | select(has("checkpoint")).checkpoint) |=
      ("checkpoints/" + (split("/") | last)) | .bind = "0.0.0.0:8080"' \
    server.example.json > "$MODEL_CONFIG/server.json"
  ls -lh "$MODEL_CONFIG/checkpoints/"
)
```

After both files are listed, upload the staged directory and deploy it.

```bash
scp -r -P "$SSH_PORT" "$MODEL_CONFIG" "$ADMIN@${VPS}:sequence-bootstrap/models-v1"
ssh -p "$SSH_PORT" "$ADMIN@$VPS" '
  set -e
  sudo mkdir -m 0755 /opt/sequence/config/models-v1
  sudo install -d -m 0755 /opt/sequence/config/models-v1/checkpoints
  sudo install -m 0644 ~/sequence-bootstrap/models-v1/server.json /opt/sequence/config/models-v1/
  sudo install -m 0644 ~/sequence-bootstrap/models-v1/checkpoints/*.bpk /opt/sequence/config/models-v1/checkpoints/
'
gh workflow run deploy.yml -R "$REPO" --ref main -f run_id="$RUN_ID" -f config=models-v1
```

Use a new directory, such as `models-v2`, for future checkpoint or JSON changes. Keep the active and previous config directories and image digests available for rollback.

## Inspect and roll back

Run these commands on the VPS. Recreate the `sequence_docker` helper from step 1 if you opened a new shell.

```bash
sudo jq . /opt/sequence/state/deployment.json
sequence_docker ps --filter label=com.docker.compose.project=sequence
sequence_docker logs --tail 100 sequence-server-1
sequence_docker stats --no-stream sequence-server-1 sequence-frontend-1
sudo -H -u sequence-deploy /opt/sequence/deploy/deploy.sh rollback
```

The state file records both image digests, the commit, and the server config version. Rollback deploys the previous successful release. A failed first deploy removes its Sequence containers. A deploy or rollback that replaces the Rust container ends active matches because they live in memory.

To recover the app and its trained opponents after a VPS loss, include `/opt/sequence/config`, `/opt/sequence/deploy`, `/opt/sequence/site.env` and `/opt/sequence/state/deployment.json` in your backup policy.
