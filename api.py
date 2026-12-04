"""FastAPI production gateway for NeuroRoute."""

import json
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from db import get_recent_logs, log_request
from executor import run_neuroroute
from llm import call_model
from prompts import SYSTEM_PROMPT


_ROOT = Path(__file__).resolve().parent

app = FastAPI(title="NeuroRoute AI Gateway", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RouteRequest(BaseModel):
    """Request body for one NeuroRoute execution."""

    query: str = Field(min_length=1, max_length=2000)
    conf_threshold: float = Field(0.50, ge=0.0, le=1.0)
    use_llm_judge: bool = False


class CompareRequest(BaseModel):
    """Request body for adaptive versus fixed-large comparison."""

    query: str = Field(min_length=1, max_length=2000)
    conf_threshold: float = Field(0.50, ge=0.0, le=1.0)


@app.get("/api/health")
def health() -> dict:
    """Report service health and available routing tiers."""
    return {
        "status": "ok",
        "service": "neuroroute",
        "tiers": ["small", "large_fallback", "medium", "large"],
    }


@app.post("/api/route")
def route(request: RouteRequest) -> dict:
    """Execute NeuroRoute, save the trace, and return the result."""
    try:
        result = run_neuroroute(
            request.query,
            conf_threshold=request.conf_threshold,
            use_llm_judge=request.use_llm_judge,
        )
        result["log_id"] = log_request(result)
        return result
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="NeuroRoute request failed.",
        )


@app.post("/api/compare")
def compare(request: CompareRequest) -> dict:
    """Compare one adaptive route with an always-large fixed route."""
    try:
        nr_result = run_neuroroute(
            request.query,
            conf_threshold=request.conf_threshold,
        )
        large_result = call_model(
            "large",
            request.query,
            system=SYSTEM_PROMPT,
        )
        return {
            "neuroroute": nr_result,
            "always_large": large_result,
        }
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Comparison request failed.",
        )


@app.get("/api/benchmarks")
def benchmarks() -> dict:
    """Load honest tuning, held-out, and route-distribution data."""
    tuning_path = _ROOT / "results" / "tuning_and_heldout.json"
    heldout_path = _ROOT / "results" / "heldout_neuroroute.json"

    if not tuning_path.exists():
        raise HTTPException(status_code=404, detail="Held-out tuning summary not found.")
    if not heldout_path.exists():
        raise HTTPException(status_code=404, detail="Held-out NeuroRoute results not found.")

    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))
    route_counts = Counter(
        " -> ".join(record["plan_nodes"]) if record["plan_nodes"] else "(no plan)"
        for record in heldout
    )
    return {
        "tuning_sweep": tuning["tuning_sweep"],
        "best_threshold": tuning["best_threshold"],
        "heldout_comparison": tuning["baseline_heldout_comparison"],
        "heldout_neuroroute": tuning["heldout_neuroroute"],
        "escalation_outcomes": tuning["escalation_outcome_breakdown"],
        "route_distribution": dict(route_counts),
        "neuroroute_accuracy_pct": tuning["heldout_neuroroute"]["accuracy_pct"],
    }


@app.get("/api/demo-queries")
def demo_queries() -> list[dict]:
    """Load the six held-out demo queries."""
    path = _ROOT / "eval" / "demo_queries.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Demo queries not found.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/logs")
def logs() -> list[dict]:
    """Return the 20 most recent API request traces."""
    return get_recent_logs(limit=20)


if Path("results/charts").exists():
    app.mount(
        "/charts",
        StaticFiles(directory="results/charts"),
        name="charts",
    )


if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="frontend")
