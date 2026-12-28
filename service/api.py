"""Single-worker local research service. Scoring never writes applicant data."""
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .monitor import Monitor
from .release import bootstrap
from .scoring import EXAMPLE, Profile


class Result(BaseModel):
    probability: float
    points: float
    run_id: str


def create_app(loader=bootstrap):
    @asynccontextmanager
    async def lifespan(app):
        app.state.card, app.state.release, app.state.summary = loader()
        app.state.monitor = Monitor()
        yield

    app = FastAPI(title="HELOC research API", version="1.0", lifespan=lifespan,
                  description="Synthetic demonstrations only. Estimates refer to a resampled "
                              "historical cohort. No approval or decline decisions.")

    @app.middleware("http")
    async def measure(request: Request, call_next):
        if request.url.path != "/v1/score" or request.method != "POST":
            return await call_next(request)
        start, status = perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            app.state.monitor.record(status, (perf_counter() - start) * 1000,
                                     getattr(request.state, "probability", None))

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(status_code=422, content={"detail": "Check the 23 HELOC fields, "
                                                      "integer types and allowed special codes."})

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.get("/health")
    def health():
        return {"ready": True, "run_id": app.state.card.run}

    @app.get("/v1/example")
    def example():
        return EXAMPLE

    @app.post("/v1/score", response_model=Result)
    def score(profile: Profile, request: Request):
        """Estimate 24-month serious delinquency in the historical sample."""
        result = app.state.card.score(profile.model_dump())
        request.state.probability = result["probability"]
        return result

    @app.get("/v1/monitor")
    def monitor():
        return dict(release=app.state.release, historical=app.state.summary,
                    window=app.state.monitor.report(app.state.summary["train_counts"]))

    return app


app = create_app()
