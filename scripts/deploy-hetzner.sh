#!/usr/bin/env bash
# Deploy the NLP stack on the Hetzner server: fast-forward the checkout to
# origin/main, then rebuild and restart with the arm64 override.
#
#   ~/nlp-learning-workflow/scripts/deploy-hetzner.sh          # pull + up
#   ~/nlp-learning-workflow/scripts/deploy-hetzner.sh --no-pull  # rebuild what is checked out
#
# Run it on the server, as the user that owns the checkout. It refuses a dirty
# tree or a branch that cannot fast-forward, rather than merging or
# discarding anything. Named volumes (database, Qdrant, uploads) are never
# touched. See docs/hetzner.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRANCH="${DEPLOY_BRANCH:-main}"
COMPOSE=(docker compose -f "$ROOT/docker-compose.yml" -f "$ROOT/docker-compose.hetzner.yml")
PULL=1
[[ "${1:-}" == "--no-pull" ]] && PULL=0

if [[ ! -f "$ROOT/.env" ]]; then
  echo "deploy: $ROOT/.env is missing (compose reads app secrets from it)" >&2
  exit 1
fi

if (( PULL )); then
  if [[ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]]; then
    echo "deploy: tracked files in $ROOT have local changes; refusing to pull" >&2
    exit 1
  fi
  git -C "$ROOT" fetch --quiet origin "$BRANCH"
  git -C "$ROOT" checkout --quiet "$BRANCH"
  git -C "$ROOT" merge --ff-only --quiet "origin/$BRANCH"
fi
echo "deploy: $(git -C "$ROOT" log -1 --format='%h %s')"

"${COMPOSE[@]}" up -d --build --remove-orphans

# Wait for the web UI's own health check, the same probe the image uses.
for _ in $(seq 1 60); do
  if curl -fsS -o /dev/null http://127.0.0.1:3020/health; then
    echo "deploy: web UI healthy on 127.0.0.1:3020"
    docker image prune -f >/dev/null
    exit 0
  fi
  sleep 3
done
echo "deploy: web UI did not answer /health within 180s" >&2
"${COMPOSE[@]}" ps >&2
exit 1
