# Running the stack on the Hetzner server

The Hetzner box is a CAX11: arm64 (aarch64), 2 vCPU, 4 GB RAM with swap and
zram, and about 9 GB of free disk before this stack. It has no GPU. Other
things run on it, so leave containers, volumes and services that are not this
stack's alone.

The checkout lives at `~/nlp-learning-workflow`. Everything runs with
`docker-compose.yml` plus `docker-compose.hetzner.yml`; the override's header
lists what it trims and why.

## Deploy

    ~/nlp-learning-workflow/scripts/deploy-hetzner.sh

It fast-forwards the checkout to `origin/main` and restarts the app. The code
is bind-mounted read-only, so a deploy rebuilds nothing unless the Dockerfile
or a requirements file changed. A rebuild needs about 7 GB of free disk. With
less than that free, the script stops before pulling and changes nothing.
`--no-pull` redeploys whatever is checked out.

There is no CI deploy. Run the script over `ssh` after a merge to main.

## What does not run here

- **SearXNG** and the **playground runner** are behind compose profiles
  (`--profile searxng`, `--profile playground`). Without SearXNG, discovery
  uses arXiv alone and its stage names the SearXNG failure. Without the
  runner, playground code cells cannot run. Status shows both as down.
- **IndexTTS** (GPU voice engine) and the voices folder are not here. There is
  no cloud-voice fallback in the code. Existing episodes play, and podcast
  scripts still generate on Claude/DeepSeek, but new audio cannot be made:
  `POST /api/podcast/tts/generate` answers 404 for any voice, because there are
  no voice files. With a voice file it would queue and wait for IndexTTS,
  which reports `not_running`.
- The **daily run** needs no GPU. It runs on the API models and the local CPU
  embedder. It is controlled from the Daily run page, as on the desktop.

## Memory

Measured on 2026-12-11. Idle, the five containers use about 1.1 GB; webui
grows to about 1.3 GB resident once the embedder and the episode pages have
loaded, and the whole stack then sits near 1.5 GB. Extracting, chunking and embedding a
PDF in the scheduler, as an ingest does, took it to 1.09 GiB, and the host's
available memory fell to about 320 MB, with swap as the backstop. Each service
has a memory cap with swap allowed above it, so one process cannot take the
box down. Two heavy jobs at once (a daily run and a podcast) are the case to
watch.

## Rebuilding the image

Needed only when the Dockerfile or a requirements file changes. The first
build used about 7.6 GB transiently and leaves a 3.9 GB image (Docker 29 keeps
both compressed and unpacked layers). With the old image removed this box has
about 6.4 GB, so an on-box rebuild may not fit. Choose one:

- Build `nlp-app:hetzner` for linux/arm64 elsewhere with the same build args
  and label (see the override), then
  `docker save nlp-app:hetzner | ssh <server> docker load`.
- Free disk on the box, then
  `docker compose -f docker-compose.yml -f docker-compose.hetzner.yml stop webui scheduler`,
  `docker image rm nlp-app:hetzner`, `docker builder prune -af`, and run the
  deploy script.
- Move to a plan with more disk (the CAX21 has 80 GB).

## First-time restore (how this box was set up)

1. Clone over HTTPS to `~/nlp-learning-workflow` and copy the app's `.env` in
   (mode 600).
2. `up -d db postgrest qdrant`. The first start runs `db/init/`. Then drop the
   initialized database and restore the dump into an empty one. Restoring over
   `schema.sql` collides on constraint names.

       docker exec nlp_postgres psql -U nlp -d postgres -c "DROP DATABASE nlp WITH (FORCE)" -c "CREATE DATABASE nlp OWNER nlp"
       docker exec nlp_postgres pg_restore -U nlp -d nlp --exit-on-error /tmp/nlp.dump

   The roles `web_anon` and `authenticator` are cluster-level and survive the
   drop.
3. Qdrant: upload only the collection the `nlp_chunks` alias points at, then
   create the alias. Snapshots do not carry aliases.

       curl -X POST "http://127.0.0.1:3023/collections/<name>/snapshots/upload?priority=snapshot&wait=true" -F "snapshot=@<file>"
       curl -X POST http://127.0.0.1:3023/collections/aliases -H 'Content-Type: application/json' \
         -d '{"actions":[{"create_alias":{"collection_name":"<name>","alias_name":"nlp_chunks"}}]}'

4. `up --no-start webui` creates the `nlp_uploads` and `nlp_playground_data`
   volumes. Untar the volume archives into them from a throwaway root
   container, and untar `NLP-Podcasts` and `NLP-Vault` into `~`.
5. Run the deploy script. It builds the image the first time, and needs
   about 7.5 GB free to do so: do it before restoring the data, or keep the
   archives elsewhere.
