from __future__ import annotations

import logging
import uuid
from collections.abc import Generator
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Annotated

import orjson
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from app.models import (
    HealthResponse,
    SchemaResponse,
    VerificationRequest,
    VerificationResponse,
)
from app.settings import ROOT, Settings, get_settings
from app.verification_service import VerificationService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Verifiable Intelligence",
    description="Multi-agent verification workbench for BigQuery retail spend analytics.",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def get_service(settings: Annotated[Settings, Depends(get_settings)]) -> VerificationService:
    if not hasattr(app.state, "verification_service"):
        logger.info("Initializing VerificationService")
        app.state.verification_service = VerificationService(settings)
    return app.state.verification_service


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(Path(ROOT, "static", "index.html"))


@app.get("/api/health", response_model=HealthResponse, tags=["Meta"])
def health(
    settings: Annotated[Settings, Depends(get_settings)],
    service: Annotated[VerificationService, Depends(get_service)],
    response: Response,
) -> HealthResponse:
    response.headers["Cache-Control"] = "no-store"
    return HealthResponse(
        ok=True,
        app=settings.app_name,
        env=settings.app_env,
        version=settings.app_version,
        allowedModels=settings.app_allowed_models,
        defaultModel=settings.app_default_model,
        datasetName=service.allowlist.datasetName,
        datasetSummary=service.allowlist.datasetSummary,
        sampleQuestions=service.allowlist.all_sample_questions()
        or settings.app_sample_questions,
    )


@app.get("/api/schema", response_model=SchemaResponse, tags=["Schema"])
def schema(
    service: Annotated[VerificationService, Depends(get_service)],
    response: Response,
) -> SchemaResponse:
    try:
        response.headers["Cache-Control"] = "no-store"
        return service.schema()
    except Exception as exc:
        logger.exception("Schema fetch failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/verify", response_model=VerificationResponse, tags=["Verification"])
def verify(
    request: VerificationRequest,
    service: Annotated[VerificationService, Depends(get_service)],
) -> VerificationResponse:
    try:
        return service.run(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_public_error(str(exc))) from exc
    except Exception as exc:
        logger.exception("Verification failed")
        raise HTTPException(status_code=500, detail=_public_error(str(exc))) from exc


@app.post("/api/verify/stream", tags=["Verification"])
def verify_stream(
    request: VerificationRequest,
    service: Annotated[VerificationService, Depends(get_service)],
) -> StreamingResponse:
    queue: Queue[tuple[str, object] | None] = Queue()
    request_id = str(uuid.uuid4())[:8]

    def emit(event: str, data: dict) -> None:
        queue.put((event, data))

    def stream() -> Generator[bytes, None, None]:
        def worker() -> None:
            logger.info("[%s] verify stream started", request_id)
            try:
                service.run(request, emit=emit)
            except Exception as exc:
                logger.exception("[%s] verify stream failed", request_id)
                queue.put(("error", {"message": _public_error(str(exc))}))
            finally:
                queue.put(None)

        Thread(target=worker, daemon=True, name=f"verify-{request_id}").start()
        while True:
            item = queue.get()
            if item is None:
                break
            yield _sse(item[0], item[1])

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/runs/{run_id}", response_model=VerificationResponse, tags=["Verification"])
def get_run(
    run_id: str,
    service: Annotated[VerificationService, Depends(get_service)],
) -> VerificationResponse:
    response = service.get_run(run_id)
    if response is None:
        raise HTTPException(status_code=404, detail="Run not found or expired.")
    return response


def _sse(event: str, data: object) -> bytes:
    payload = orjson.dumps(data).decode("utf-8")
    return f"event: {event}\ndata: {payload}\n\n".encode()


def _public_error(message: str) -> str:
    """Translate common infrastructure failures into presentation-safe copy."""
    lowered = message.lower()
    if "pricing unknown" in lowered or ("model" in lowered and "unknown" in lowered):
        return (
            "The selected model is not available through the configured proxy. "
            "Choose gpt-5.4-mini, or update APP_ALLOWED_MODELS."
        )
    if "no executable agent result" in lowered:
        return (
            "No agent proposal could be safely executed. Try Guided check, "
            "or ask a question using fields in the approved dataset."
        )
    return message
