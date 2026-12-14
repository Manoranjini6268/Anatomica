"""Local FastAPI service. Binds to localhost only; no telemetry, no uploads."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import METRIC_DEFINITION, __version__
from .errors import AnatomicaError, InvalidInput
from .jobs import TERMINAL
from .schemas import (AnnotationCreate, AttentionRequest, DecodeRequest, ExperimentConfig,
                      LoadModelRequest, PromptRequest, SettingsUpdate)
from .settings import Settings
from .suites import SuiteDefinition, example_suites
from .workbench import Workbench

# Installed wheel: UI bundled inside the package. Source checkout: the Vite build output.
_PACKAGED_WEB = Path(__file__).resolve().parent / "_web"
WEB_DIST = _PACKAGED_WEB if _PACKAGED_WEB.exists() else Path(__file__).resolve().parents[2] / "web" / "dist"


def create_app(settings: Settings | None = None, isolated_worker: bool = True,
               workbench: Workbench | None = None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["wb"] = workbench or Workbench(settings, isolated_worker=isolated_worker)
        yield
        state["wb"].close()

    app = FastAPI(title="Anatomica", version=__version__, lifespan=lifespan)

    def wb() -> Workbench:
        return state["wb"]

    @app.exception_handler(AnatomicaError)
    async def _anatomica_error(_: Request, exc: AnatomicaError):
        return JSONResponse(status_code=exc.http_status, content={"error": exc.to_dict()})

    @app.exception_handler(KeyError)
    async def _key_error(_: Request, exc: KeyError):
        return JSONResponse(status_code=404, content={"error": {"code": "not_found",
                                                                "message": str(exc.args[0])}})

    # ------------------------------------------------------------- system
    @app.get("/health")
    def health():
        return {"ok": True, "version": __version__, "metric_definition": METRIC_DEFINITION}

    @app.get("/system")
    def system():
        return wb().system()

    @app.get("/settings")
    def get_settings():
        return wb().settings.model_dump(mode="json")

    @app.put("/settings")
    def put_settings(body: SettingsUpdate):
        return wb().update_settings(body.model_dump()).model_dump(mode="json")

    @app.post("/cleanup")
    def cleanup():
        return wb().cleanup()

    # ------------------------------------------------------------- models
    @app.get("/models")
    def models():
        return {"models": wb().models(), "loaded": wb().loaded}

    @app.post("/models/load")
    def load_model(body: LoadModelRequest):
        return wb().load_model(body.model, body.device, body.dtype).summary()

    @app.post("/models/unload")
    def unload_model():
        return wb().unload()

    # ---------------------------------------------------- interactive ops
    @app.post("/tokenize")
    def tokenize(body: PromptRequest):
        return wb().sync("tokenize", body.model_dump())

    @app.post("/forward")
    def forward(body: PromptRequest):
        return wb().sync("forward", body.model_dump())

    @app.post("/logit-lens")
    def logit_lens(body: PromptRequest):
        return wb().sync("logit_lens", body.model_dump())

    @app.post("/decode")
    def decode(body: DecodeRequest):
        return wb().sync("decode", body.model_dump())

    @app.post("/attention")
    def attention(body: AttentionRequest):
        return wb().sync("attention", body.model_dump())

    # -------------------------------------------------------- experiments
    @app.get("/experiments")
    def list_experiments(limit: int = 100):
        return {"experiments": wb().store.experiments(limit)}

    @app.post("/experiments", status_code=201)
    def create_experiment(config: ExperimentConfig):
        return wb().create_experiment(config)

    @app.get("/experiments/{eid}")
    def get_experiment(eid: str):
        return wb().store.experiment(eid)

    @app.delete("/experiments/{eid}")
    def delete_experiment(eid: str):
        wb().store.experiment(eid)
        wb().store.delete_experiment(eid)
        return {"deleted": eid}

    @app.post("/experiments/{eid}/pin")
    def pin_experiment(eid: str, pinned: bool = True):
        return wb().store.set_pinned(eid, pinned)

    @app.post("/experiments/{eid}/run", status_code=202)
    def run_experiment(eid: str):
        return wb().run_experiment(eid).summary()

    @app.get("/experiments/{eid}/export")
    def export_experiment(eid: str, run_id: str | None = None):
        filename, data = wb().export(eid, run_id)
        return Response(content=data, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/experiments/{eid}/annotations")
    def list_annotations(eid: str):
        wb().store.experiment(eid)
        return {"annotations": wb().store.annotations(eid)}

    @app.post("/experiments/{eid}/annotations", status_code=201)
    def add_annotation(eid: str, body: AnnotationCreate):
        return wb().store.add_annotation(eid, body.text, body.label, body.run_id, body.target)

    @app.delete("/annotations/{aid}")
    def delete_annotation(aid: str):
        wb().store.delete_annotation(aid)
        return {"deleted": aid}

    # ------------------------------------------------------------- suites
    @app.get("/suites")
    def list_suites(limit: int = Query(100, ge=1, le=1000)):
        return {"suites": wb().store.suites(limit), "running": list(wb()._suites)}

    @app.get("/suites/examples")
    def list_example_suites():
        return {"examples": example_suites()}

    @app.post("/suites", status_code=201)
    def start_suite(body: SuiteDefinition):
        return wb().start_suite(body.model_dump(mode="json"))

    @app.get("/suites/{sid}")
    def get_suite(sid: str):
        return wb().suite(sid)

    @app.post("/suites/{sid}/cancel")
    def cancel_suite(sid: str):
        return wb().cancel_suite(sid)

    @app.delete("/suites/{sid}")
    def delete_suite(sid: str):
        if sid in wb()._suites:
            raise InvalidInput("Cancel the suite before deleting it.")
        wb().store.delete_suite(sid)
        return {"deleted": sid}

    # --------------------------------------------------------------- jobs
    @app.get("/jobs")
    def list_jobs():
        return {"jobs": wb().scheduler.list()}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        job = wb().scheduler.get(job_id)
        return {**job.summary(), "result": job.result}

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return wb().scheduler.cancel(job_id).summary()

    @app.get("/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request):
        job = wb().scheduler.get(job_id)

        async def stream():
            sent = 0
            while True:
                events = job.events
                while sent < len(events):
                    ev = events[sent]
                    sent += 1
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
                if job.status in TERMINAL and sent >= len(job.events):
                    final = {**job.summary(), "result": job.result}
                    yield f"event: end\ndata: {json.dumps(final)}\n\n"
                    return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(0.1)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    # --------------------------------------------------------------- runs
    @app.get("/runs/{rid}")
    def get_run(rid: str):
        return wb().store.run(rid)

    @app.get("/runs/{rid}/interventions")
    def get_interventions(rid: str):
        return {"interventions": wb().store.interventions(rid)}

    @app.get("/runs/{rid}/tensor")
    def get_tensor(rid: str, name: str = "delta", layer: int | None = None,
                   head: int | None = None):
        return wb().tensor(rid, name, layer, head)

    @app.get("/compare")
    def compare(a: str = Query(...), b: str = Query(...)):
        return wb().compare(a, b)

    # ------------------------------------------------------------ web UI
    if WEB_DIST.exists():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")

    return app
