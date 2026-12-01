import asyncio
import hashlib
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_MISSED
from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Must run before the local imports below: they pull in nlp_pillars.config, and
# db.get_client() reads os.environ directly rather than going through Settings.
load_dotenv()

from .routers import dashboard, papers, lessons, quiz, pipeline, analytics, pillars, discovery, podcast, activity, daily_run, linguistics
from .routers.api import pillars as api_pillars, uploads as api_uploads, quiz as api_quiz, discovery as api_discovery, podcast as api_podcast, pipeline_runs as api_pipeline_runs, papers as api_papers, system_status as api_system_status, graph as api_graph, map as api_map, queue_external as api_queue_external, spend as api_spend, playground_runner as api_playground_runner, playgrounds as api_playgrounds
from .routers.api import follow_along as api_follow_along
from .routers.api import connections as api_connections
from .routers.api import daily_run as api_daily_run
from .access import AccessMiddleware
from .services import cloud_publish_service, cloud_review_sync_service, run_service

logger = logging.getLogger(__name__)

#: Long pipeline runs get their own small pool. APScheduler's default is 10 threads,
#: which here would mean ten Orchestrators hammering the LLM APIs at once; two is
#: enough for a single-user tool and keeps memory sane given each run holds a parsed
#: PDF.
_MAX_CONCURRENT_RUNS = 2


def static_asset_version() -> str:
    """Short hash of static files so CSS and JS URLs change when the files do."""
    root = Path(__file__).resolve().parent / "static"
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.stat().st_mtime_ns.to_bytes(8, "little", signed=False))
    return digest.hexdigest()[:12]


def create_app() -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Own the background scheduler for the life of the application.

        This is the first thing in webui to start a scheduler — the existing
        BackgroundJobsService runs only in the separate `scheduler` container. The two
        are independent on purpose: a webui restart must not disturb the nightly run,
        and vice versa.
        """
        scheduler = BackgroundScheduler(
            timezone=timezone.utc,
            executors={"default": ThreadPoolExecutor(max_workers=_MAX_CONCURRENT_RUNS)},
            job_defaults={
                "coalesce": True,
                "max_instances": 1,
                # Belt and braces with the per-job value in run_service.dispatch_run:
                # APScheduler's built-in default is 1 second, and a job that reaches
                # the executor later than that is silently discarded.
                "misfire_grace_time": None,
            },
        )
        # Second line of defence. execute_run records its own failure, but a job that
        # never ran at all cannot.
        scheduler.add_listener(run_service.on_job_error, EVENT_JOB_ERROR | EVENT_JOB_MISSED)
        scheduler.start()

        app.state.scheduler = scheduler
        #: run_id -> threading.Event. The only way to stop a run: nothing can
        #: interrupt synchronous Python, so cancellation is checked at stage
        #: boundaries inside the Orchestrator.
        app.state.cancel_events = {}

        swept = run_service.sweep_interrupted_runs_on_startup()
        if swept:
            logger.warning(f"Marked {swept} abandoned pipeline run(s) as interrupted")

        # Durable podcast audio waiters survive restarts. The single-instance pump
        # resumes the oldest pending request as soon as IndexTTS passes its full
        # contract probe, and keeps checking while the local service is offline.
        scheduler.add_job(
            run_service.pump_podcast_audio_queue,
            args=[scheduler, app.state.cancel_events],
            id="podcast-audio-queue-pump",
            name="Podcast audio queue pump",
            trigger="interval",
            seconds=3,
            next_run_time=datetime.now(timezone.utc),
            max_instances=1,
            coalesce=True,
            misfire_grace_time=None,
        )

        # Keeps the cloud reader current. Off unless CLOUD_PUBLISH_ENABLED; a
        # problem starting it is logged and the app starts anyway.
        cloud_publish_service.start()
        # Pulls the phone's reviews into the review log (same switch, same token).
        cloud_review_sync_service.start()

        try:
            yield
        finally:
            cloud_review_sync_service.stop()
            cloud_publish_service.stop()
            # Ask in-flight runs to stop at their next stage boundary, then wait.
            # shutdown(wait=True) does NOT interrupt a running job — it cannot — so
            # without setting the events first this would block until the current
            # stage finished naturally.
            for event in app.state.cancel_events.values():
                event.set()
            scheduler.shutdown(wait=True)

    app = FastAPI(title="NLP Workflow Web UI", version="0.1.0", lifespan=lifespan)

    # Outermost: nothing below it runs for a remote request without a verified
    # Cloudflare Access token. See webui/access.py.
    app.add_middleware(AccessMiddleware)

    app.mount("/static", StaticFiles(directory="webui/static"), name="static")
    templates = Jinja2Templates(directory="webui/templates")
    templates.env.globals["asset_v"] = static_asset_version()
    app.state.templates = templates

    # Include API routers
    # NOTE: webui/routers/api/script_download.py is deliberately NOT registered —
    # importing it aborts startup (FastAPI rejects its Optional[BackgroundTasks]
    # annotation at decoration time). See that module's docstring.
    app.include_router(api_pillars.router)
    app.include_router(api_uploads.router)
    app.include_router(api_quiz.router)
    app.include_router(api_discovery.router)
    app.include_router(api_podcast.router)
    app.include_router(api_pipeline_runs.router)
    app.include_router(api_papers.router)
    app.include_router(api_system_status.router)
    app.include_router(api_graph.router)
    app.include_router(api_map.router)
    app.include_router(api_queue_external.router)
    app.include_router(api_connections.router)
    app.include_router(api_spend.router)
    app.include_router(api_playground_runner.router)
    app.include_router(api_playgrounds.router)
    app.include_router(api_follow_along.router)
    app.include_router(api_daily_run.router)

    # Include page routers
    app.include_router(dashboard.router)
    app.include_router(papers.router)
    app.include_router(lessons.router)
    app.include_router(quiz.router)
    app.include_router(pipeline.router)
    app.include_router(activity.router)
    app.include_router(daily_run.router)
    app.include_router(analytics.router)
    app.include_router(pillars.router)
    app.include_router(discovery.router)
    app.include_router(podcast.router)
    app.include_router(linguistics.router)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        from nlp_pillars.vector_health import cached_vector_health

        try:
            vectors_health = await asyncio.to_thread(cached_vector_health)
        except Exception as exc:
            logger.exception("vector health could not be collected")
            vectors_health = {
                "ok": False,
                "failure": "vector_health_failed",
                "detail": str(exc).strip().splitlines()[0][:180],
                "targets": [],
            }
        return {"ok": bool(vectors_health.get("ok")), "vectors": vectors_health}

    return app


app = create_app()
