"""Smoke tests for the NeuroRoute FastAPI gateway."""

from fastapi.testclient import TestClient

from api import app


def main() -> None:
    """Check health, benchmark, demo, route, and log endpoints."""
    with TestClient(app) as client:
        health = client.get("/api/health")
        print("health:", health.status_code, health.json())
        assert health.status_code == 200

        benchmarks = client.get("/api/benchmarks")
        print("benchmarks:", benchmarks.status_code)
        benchmark_json = benchmarks.json()
        accuracy = benchmark_json["neuroroute_accuracy_pct"]
        print("neuroroute accuracy:", accuracy)
        assert benchmarks.status_code == 200
        assert accuracy == 84.0

        demos = client.get("/api/demo-queries")
        print("demo-queries:", demos.status_code, len(demos.json()))
        assert demos.status_code == 200
        assert len(demos.json()) == 6

        route = client.post(
            "/api/route",
            json={
                "query": "Which is the only mythical creature found in the Chinese zodiac?"
            },
        )
        print("route:", route.status_code)
        route_json = route.json()
        assert route.status_code == 200
        print("plan_nodes:", route_json["plan_nodes"])
        print("confidence:", route_json["confidence"])
        print("total_cost_usd:", route_json["total_cost_usd"])
        print("answer_text:", route_json["answer_text"])

        logs = client.get("/api/logs")
        print("logs:", logs.status_code)
        log_json = logs.json()
        assert logs.status_code == 200
        assert any(
            log["id"] == route_json["log_id"]
            and log["query"]
            == "Which is the only mythical creature found in the Chinese zodiac?"
            for log in log_json
        )
        print("saved log id:", route_json["log_id"])


if __name__ == "__main__":
    main()
