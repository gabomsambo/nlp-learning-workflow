# NLP Learning Workflow - Production Dockerfile
#
# Pinned to a patch release, not the floating `3.12-slim` tag: the whole point
# of pinning requirements is that a rebuild resolves to the same stack, and a
# moving interpreter undoes half of that. 3.12 (not 3.11) is the real floor —
# atomic-agents requires >= 3.12.
FROM python:3.12.13-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    libpq-dev \
    poppler-utils \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Create app user for security
RUN useradd --create-home --shell /bin/bash appuser

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt requirements.lock.txt ./

# Install Python dependencies.
#
# Both files are passed to a single pip invocation on purpose. The lock file is
# the authoritative transitive set; requirements.txt is the human-facing direct
# list. Resolving them together means pip fails the build if the two ever drift
# apart, instead of the lock quietly winning.
#
# REQS exists only for the lock-regeneration recipe documented in
# requirements.txt: build with `--build-arg REQS=requirements.txt` to resolve
# the direct pins fresh, then `pip freeze` the result into the lock.
#
# REQS_EXCLUDE is an extended regex of requirement lines to drop from every
# file before installing. Empty by default, so the normal build is unchanged.
# docker-compose.hetzner.yml sets it for the arm64 server: the lock carries
# sixteen nvidia-* packages, triton and torch, gigabytes of CUDA a 4 GB box
# with no GPU cannot use, and torch/torchvision/layoutparser serve only the
# layout-parser extractor, which always fails anyway (see AGENTS.md, "PDF
# extraction"). Without them pdf_loader goes straight to pymupdf4llm.
ARG REQS="requirements.lock.txt requirements.txt"
ARG REQS_EXCLUDE=""
RUN set -e; args=""; \
    for f in $REQS; do \
      if [ -n "$REQS_EXCLUDE" ]; then grep -vE "$REQS_EXCLUDE" "$f" > "/tmp/$f"; else cp "$f" "/tmp/$f"; fi; \
      args="$args -r /tmp/$f"; \
    done; \
    pip install --no-cache-dir $args; \
    rm -f /tmp/requirements*.txt

# Copy application code
COPY nlp_pillars/ ./nlp_pillars/
COPY webui/ ./webui/
COPY scripts/ ./scripts/

# Retained uploaded PDFs live here (docker-compose backs it with the
# nlp_uploads named volume). Created in the image, before the chown below, so a
# fresh empty named volume is seeded with appuser ownership — Docker copies the
# image directory's contents *and* permissions into it, and a root-owned mount
# point would make every upload fail for the non-root user.
RUN mkdir -p /app/data/uploads /app/data/podcast_audio /app/data/tts-downloads /app/data/tts-previews
# Paper Playground datasets (the playground_data volume, docs/PLAYGROUND.md).
# Same reason: a fresh volume must be writable by appuser.
RUN mkdir -p /app/playground-data

# Change ownership to app user
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose port for WebUI
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command runs the WebUI
CMD ["uvicorn", "webui.app:app", "--host", "0.0.0.0", "--port", "8000"]

