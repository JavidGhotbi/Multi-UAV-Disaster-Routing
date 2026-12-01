
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CONFIGURATIONS = [
    "standard",
    "uniqueness_only",
    "full_diversity",
]

CONFIG_LABELS = {
    "standard": "Standard",
    "uniqueness_only": "Uniqueness Only",
    "full_diversity": "Full Diversity",
}

PREFERENCES = {
    "makespan_priority": {
        "label": "Makespan priority",
        "marker": "X",
    },
    "weighted_arrival_priority": {
        "label": "Weighted Arrival priority",
        "marker": "P",
    },
    "balanced": {
        "label": "Balanced",
        "marker": "D",
    },
}

INSTANCE_SIZES = [10, 40, 80]


def get_instance_name(num_points):
    return "small" if num_points == 10 else str(num_points)


def get_nondominated_solutions(data):
    """Return unique nondominated objective pairs."""

    data = data.drop_duplicates(
        subset=["makespan_min", "weighted_arrival"]
    ).copy()

    values = data[
        ["makespan_min", "weighted_arrival"]
    ].to_numpy(dtype=float)

    keep = []

    for i, current in enumerate(values):
        dominated = (
            (values <= current).all(axis=1)
            & (values < current).any(axis=1)
        )

        keep.append(not dominated.any())

    return data.loc[keep].reset_index(drop=True)


def load_pareto_data(num_points, configuration):
    path = (
        Path("results")
        / "ablation_equal_budget"
        / f"n{num_points}"
        / configuration
        / "pareto_solutions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    data = pd.read_csv(path)

    required_columns = {
        "seed",
        "makespan_min",
        "weighted_arrival",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )

    return get_nondominated_solutions(data)


def plot_pareto_front(num_points, output_dir):
    """Plot pooled nondominated fronts and decision-maker selections."""

    fig, ax = plt.subplots(figsize=(10, 7))

    decision_path = (
        Path("results")
        / "decision_analysis"
        / f"n{num_points}"
        / "decision_solutions.csv"
    )

    if not decision_path.exists():
        raise FileNotFoundError(decision_path)

    decisions = pd.read_csv(decision_path)

    for configuration in CONFIGURATIONS:
        front = load_pareto_data(
            num_points,
            configuration,
        )

        ax.scatter(
            front["makespan_min"],
            front["weighted_arrival"],
            s=35,
            alpha=0.65,
            label=CONFIG_LABELS[configuration],
        )

        selected = decisions[
            decisions["configuration"] == configuration
        ]

        for _, solution in selected.iterrows():
            preference = solution["preference"]
            preference_info = PREFERENCES[preference]

            ax.scatter(
                solution["makespan_min"],
                solution["weighted_arrival"],
                marker=preference_info["marker"],
                s=150,
                edgecolors="black",
                linewidths=1.0,
                label=(
                    f"{CONFIG_LABELS[configuration]} - "
                    f"{preference_info['label']}"
                ),
                zorder=5,
            )

    ax.set_xlabel("Makespan (minutes)")
    ax.set_ylabel("Weighted Arrival Time")
    ax.set_title(
        f"Pooled Pareto Fronts and Decision Selections (n={num_points})"
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.35,
    )

    ax.legend(
        fontsize=8,
        loc="best",
    )

    fig.tight_layout()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_dir / f"pareto_front_n{num_points}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / f"pareto_front_n{num_points}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def load_ablation_comparison(num_points):
    path = (
        Path("results")
        / "ablation_equal_budget"
        / f"n{num_points}"
        / "ablation_comparison.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    data = pd.read_csv(path)

    required_columns = {
        "configuration",
        "seed",
        "best_makespan_min",
        "best_weighted_arrival",
        "unique_pareto_routes",
        "runtime_seconds",
        "total_evaluations",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )

    return data


def build_cross_instance_summary():
    """Aggregate independent runs for all instance sizes."""

    rows = []

    metrics = [
        "best_makespan_min",
        "best_weighted_arrival",
        "unique_pareto_routes",
        "runtime_seconds",
        "total_evaluations",
    ]

    for num_points in INSTANCE_SIZES:
        data = load_ablation_comparison(num_points)

        for configuration in CONFIGURATIONS:
            subset = data[
                data["configuration"] == configuration
            ]

            for metric in metrics:
                values = subset[metric].astype(float)

                rows.append({
                    "num_points": num_points,
                    "configuration": configuration,
                    "metric": metric,
                    "mean": values.mean(),
                    "std": values.std(ddof=1),
                    "min": values.min(),
                    "max": values.max(),
                    "runs": len(values),
                })

    summary = pd.DataFrame(rows)

    output_dir = Path("results") / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        output_dir / "cross_instance_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return summary


def plot_metric_comparison(summary, metric, ylabel, filename):
    """Create one method-comparison chart for each instance size."""

    output_dir = Path("results") / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    for num_points in INSTANCE_SIZES:
        fig, ax = plt.subplots(figsize=(8, 6))

        subset = summary[
            (summary["metric"] == metric)
            & (summary["num_points"] == num_points)
        ].set_index("configuration")

        means = [
            subset.loc[configuration, "mean"]
            for configuration in CONFIGURATIONS
        ]

        stds = [
            subset.loc[configuration, "std"]
            for configuration in CONFIGURATIONS
        ]

        x_positions = np.arange(len(CONFIGURATIONS))

        ax.bar(
            x_positions,
            means,
            yerr=stds,
            capsize=5,
            width=0.6,
        )

        ax.set_xlabel("Algorithm Configuration")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"{ylabel} Comparison (n={num_points})"
        )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(
            [
                CONFIG_LABELS[configuration]
                for configuration in CONFIGURATIONS
            ],
            rotation=10,
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.35,
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{filename}_n{num_points}.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig.savefig(
            output_dir / f"{filename}_n{num_points}.pdf",
            bbox_inches="tight",
        )

        plt.close(fig)


def validate_evaluation_budgets():
    """Check that all compared runs used the same evaluation budget."""

    for num_points in INSTANCE_SIZES:
        data = load_ablation_comparison(num_points)

        budgets = sorted(
            data["total_evaluations"].unique()
        )

        if len(budgets) != 1:
            raise ValueError(
                f"Inconsistent evaluation budgets for n={num_points}: "
                f"{budgets}"
            )

        print(
            f"n={num_points}: "
            f"{len(data)} runs, "
            f"{budgets[0]} evaluations per run"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Generate final NSGA-II result visualizations."
    )

    parser.add_argument(
        "--n",
        type=int,
        choices=[10, 40, 80],
        help="Generate Pareto plot for one instance size. "
             "If omitted, generate all sizes.",
    )

    args = parser.parse_args()

    output_dir = Path("results") / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nValidating evaluation budgets...")
    validate_evaluation_budgets()

    selected_sizes = (
        [args.n]
        if args.n is not None
        else INSTANCE_SIZES
    )

    print("\nGenerating Pareto front plots...")

    for num_points in selected_sizes:
        print(f"  Processing n={num_points}")

        plot_pareto_front(
            num_points,
            output_dir,
        )

    print("\nBuilding cross-instance summary...")

    summary = build_cross_instance_summary()

    print("\nGenerating comparison charts...")

    plot_metric_comparison(
        summary,
        "best_makespan_min",
        "Best Makespan (minutes)",
        "comparison_makespan",
    )

    plot_metric_comparison(
        summary,
        "best_weighted_arrival",
        "Best Weighted Arrival",
        "comparison_weighted_arrival",
    )

    plot_metric_comparison(
        summary,
        "unique_pareto_routes",
        "Unique Pareto Route Structures",
        "comparison_route_diversity",
    )

    plot_metric_comparison(
        summary,
        "runtime_seconds",
        "Runtime (seconds)",
        "comparison_runtime",
    )

    print("\nAll visualizations generated successfully.")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
