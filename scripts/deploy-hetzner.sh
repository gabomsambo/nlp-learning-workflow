#!/usr/bin/env bash
# Deploy the NLP stack on the Hetzner server (arm64, 4 GB RAM, small disk).
#
#   ~/nlp-learning-workflow/scripts/deploy-hetzner.sh            # pull main, restart
#   ~/nlp-learning-workflow/scripts/deploy-hetzner.sh --no-pull  # redeploy what is checked out
#
# The code is bind-mounted into the containers (docker-compose.hetzner.yml), so
# an ordinary deploy is a git fast-forward plus a restart. The image is rebuilt
# only when the Dockerfile or a requirements file changed, because a rebuild
# without cache needs about 7 GB of free disk. If that much is not free the
# script stops BEFORE pulling, so the running stack and its checkout stay as
# they were. See docs/hetzner.md for the manual rebuild.
#
# It refuses a dirty tree or a branch that cannot fast-forward rather than
# merging or discarding anything. Named volumes are never touched.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRANCH="${DEPLOY_BRANCH:-main}"
IMAGE="nlp-app:hetzner"
MIN_BUILD_FREE_KB="${MIN_BUILD_FREE_KB:-7500000}"
DEPS_FILES=(Dockerfile requirements.txt requirements.lock.txt)
COMPOSE=(docker compose --project-directory "$ROOT" -f "$ROOT/docker-compose.yml" -f "$ROOT/docker-compose.hetzner.yml")
PULL=1
[[ "${1:-}" == "--no-pull" ]] && PULL=0

say() { echo "deploy: $*"; }
die() { echo "deploy: $*" >&2; exit 1; }

# sha256 over the files the image is built from, at a git revision.
deps_hash() {
  local rev="$1" f
  for f in "${DEPS_FILES[@]}"; do git -C "$ROOT" show "$rev:$f"; done | sha256sum | cut -c1-16
}

[[ -f "$ROOT/.env" ]] || die "$ROOT/.env is missing (compose reads app secrets from it)"

TARGET="HEAD"
if (( PULL )); then
  [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]] \
    || die "tracked files in $ROOT have local changes; refusing to pull"
  git -C "$ROOT" fetch --quiet origin "$BRANCH"
  TARGET="origin/$BRANCH"
fi

WANT="$(deps_hash "$TARGET")"
HAVE="$(docker image inspect -f '{{index .Config.Labels "nlp.deps-hash"}}' "$IMAGE" 2>/dev/null || true)"
BUILD=0
if [[ "$WANT" != "$HAVE" ]]; then
  BUILD=1
  FREE_KB="$(df --output=avail -k / | tail -1 | tr -d ' ')"
  if (( FREE_KB < MIN_BUILD_FREE_KB )); then
    die "the image must be rebuilt (deps ${HAVE:-none} -> $WANT) but only $((FREE_KB / 1024)) MB is free and a rebuild needs about $((MIN_BUILD_FREE_KB / 1024)) MB. Nothing was changed. See docs/hetzner.md, \"Rebuilding the image\"."
  fi
fi

OLD="$(git -C "$ROOT" rev-parse HEAD)"
if (( PULL )); then
  git -C "$ROOT" checkout --quiet "$BRANCH"
  git -C "$ROOT" merge --ff-only --quiet "origin/$BRANCH"
fi
NEW="$(git -C "$ROOT" rev-parse HEAD)"
say "$(git -C "$ROOT" log -1 --format='%h %s')"

export NLP_DEPS_HASH="$WANT"
if (( BUILD )); then
  say "rebuilding $IMAGE (deps ${HAVE:-none} -> $WANT)"
  "${COMPOSE[@]}" build webui
  # The build cache is about as large as the image again; this disk cannot
  # keep both, and the next rebuild only happens when the deps change.
  docker builder prune -af >/dev/null
  docker image prune -f >/dev/null
fi

"${COMPOSE[@]}" up -d --remove-orphans
# Code is bind-mounted, so `up` alone does not load a new revision.
if (( !BUILD )) && { [[ "$OLD" != "$NEW" ]] || (( !PULL )); }; then
  "${COMPOSE[@]}" restart webui scheduler
fi

for _ in $(seq 1 60); do
  if curl -fsS -o /dev/null http://127.0.0.1:3020/health; then
    say "web UI healthy on 127.0.0.1:3020"
    exit 0
  fi
  sleep 3
done
"${COMPOSE[@]}" ps >&2
die "web UI did not answer /health within 180s"
