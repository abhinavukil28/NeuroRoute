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
    conf_threshold: float = Field(0.70, ge=0.0, le=1.0)
    use_llm_judge: bool = False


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


@app.get("/api/benchmarks")
def benchmarks() -> dict:
    """Load benchmark comparison and route-distribution data."""
    comparison_path = _ROOT / "results" / "final_comparison.json"
    results_path = _ROOT / "results" / "neuroroute_results.json"

    if not comparison_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark summary not found.")
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="NeuroRoute results not found.")

    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    route_counts = Counter(
        " -> ".join(record["plan_nodes"]) if record["plan_nodes"] else "(no plan)"
        for record in results
    )
    return {
        "comparison": comparison,
        "route_distribution": dict(route_counts),
        "neuroroute_accuracy_pct": comparison["neuroroute"]["overall"]["accuracy_pct"],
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


if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="frontend")
