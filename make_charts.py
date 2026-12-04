"""Generate presentation-ready charts from held-out tuning results."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "results" / "charts"


def load_json(path):
    """Load a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def clean_axes(ax):
    """Apply common clean academic chart styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15)


def cost_vs_accuracy(tuning, heldout_comparison):
    """Plot baseline cost/accuracy, tuning sweep, and held-out NeuroRoute point."""
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=180)
    points = [
        row for row in heldout_comparison
        if row["name"] != "neuroroute"
    ]
    for row in points:
        name = row["name"]
        label = "always_everything (oracle)" if name == "always_everything" else name
        ax.scatter(
            row["total_cost_usd"],
            row["accuracy_pct"],
            s=85,
            label=label,
        )
        ax.annotate(
            label,
            (row["total_cost_usd"], row["accuracy_pct"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8,
        )

    sweep = tuning["tuning_sweep"]
    ax.plot(
        [row["total_cost_usd"] for row in sweep],
        [row["accuracy_pct"] for row in sweep],
        color="#38bdf8",
        linewidth=2,
        marker="o",
        label="Tuning sweep",
    )
    for row in sweep:
        ax.annotate(
            f"t={row['conf_threshold']:.2f}",
            (row["total_cost_usd"], row["accuracy_pct"]),
            xytext=(4, -11),
            textcoords="offset points",
            fontsize=7,
            color="#38bdf8",
        )

    ax.scatter(
        tuning["heldout_neuroroute"]["total_cost_usd"],
        tuning["heldout_neuroroute"]["accuracy_pct"],
        marker="*",
        s=260,
        color="#22c55e",
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        label="NeuroRoute held-out",
    )
    ax.annotate(
        "$0.0117, 87.5%",
        (
            tuning["heldout_neuroroute"]["total_cost_usd"],
            tuning["heldout_neuroroute"]["accuracy_pct"],
        ),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#22c55e",
    )

    ax.set_title("Held-Out Cost vs Accuracy")
    ax.set_xlabel("Total Cost ($)")
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_ylim(45, 100)
    clean_axes(ax)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTDIR / "cost_vs_accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def path_distribution(heldout):
    """Show the share and count of each held-out execution path."""
    counts = defaultdict(int)
    for record in heldout:
        path = " -> ".join(record["plan_nodes"]) or "(no plan)"
        if record["escalated"]:
            path += " + escalated"
        counts[path] += 1

    paths = sorted(counts, key=lambda path: counts[path], reverse=True)
    values = [counts[path] for path in paths]
    shares = [100.0 * value / len(heldout) for value in values]

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=180)
    bars = ax.barh(paths, shares, color="#38bdf8")
    ax.invert_yaxis()
    ax.set_title("Held-Out Dynamic Path Distribution")
    ax.set_xlabel("Share of 40 Held-Out Queries (%)")
    clean_axes(ax)
    for bar, share, count in zip(bars, shares, values):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{share:.1f}% ({count})",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(shares) * 1.25)
    fig.tight_layout()
    fig.savefig(OUTDIR / "path_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def latency_by_path(heldout):
    """Compare average latency for execution paths."""
    grouped = defaultdict(list)
    for record in heldout:
        path = " -> ".join(record["plan_nodes"]) or "(no plan)"
        if record["escalated"]:
            path += " + escalated"
        grouped[path].append(record["total_latency_s"])

    paths = sorted(grouped, key=lambda path: sum(grouped[path]) / len(grouped[path]))
    averages = [sum(grouped[path]) / len(grouped[path]) for path in paths]

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=180)
    bars = ax.barh(paths, averages, color="#a78bfa")
    ax.invert_yaxis()
    ax.set_title("Average Latency by Execution Path")
    ax.set_xlabel("Average Latency (seconds)")
    clean_axes(ax)
    for bar, average in zip(bars, averages):
        ax.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{average:.2f}s",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(averages) * 1.25)
    fig.tight_layout()
    fig.savefig(OUTDIR / "latency_by_path.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def escalation_outcomes(tuning):
    """Plot honest escalation outcome counts."""
    audit = tuning["escalation_outcome_breakdown"]["outcomes"]
    labels = [
        "Fixed Wrong Answer",
        "Extra Cost (Already Right)",
        "Still Wrong",
        "Broke Right Answer",
    ]
    keys = [
        "fixed_wrong_answer",
        "extra_cost_already_right",
        "still_wrong",
        "broke_right_answer",
    ]
    values = [audit.get(key, 0) for key in keys]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    colors = ["#22c55e", "#38bdf8", "#94a3b8", "#f59e0b"]
    bars = ax.bar(labels, values, color=colors)
    ax.set_title("Escalation Outcomes on 40 Held-Out Queries")
    ax.set_ylabel("Escalated Query Count")
    ax.set_ylim(0, max(values + [1]) + 1)
    clean_axes(ax)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            str(value),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(
        OUTDIR / "escalation_outcomes.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    """Load results and generate all four charts."""
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tuning = load_json(ROOT / "results" / "tuning_and_heldout.json")
    heldout = load_json(ROOT / "results" / "heldout_neuroroute.json")
    heldout_comparison = tuning["baseline_heldout_comparison"]

    cost_vs_accuracy(tuning, heldout_comparison)
    path_distribution(heldout)
    latency_by_path(heldout)
    escalation_outcomes(tuning)


if __name__ == "__main__":
    main()
