
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_nondominated_solutions(data):
    """
    Remove duplicate objective vectors and retain only
    non-dominated solutions for a minimization problem.
    """

    objectives = data[
        ["makespan_min", "weighted_arrival"]
    ].copy()

    # Avoid treating negligible floating-point differences
    # as distinct objective vectors.
    objectives = objectives.round(8)

    unique_data = data.loc[
        ~objectives.duplicated()
    ].copy()

    values = unique_data[
        ["makespan_min", "weighted_arrival"]
    ].to_numpy(dtype=float)

    nondominated_mask = np.ones(
        len(values),
        dtype=bool,
    )

    for i in range(len(values)):

        dominated = np.any(
            np.all(values <= values[i], axis=1)
            &
            np.any(values < values[i], axis=1)
        )

        if dominated:
            nondominated_mask[i] = False

    return unique_data.loc[
        nondominated_mask
    ].copy()


def plot_pareto_front(
    data,
    title,
    output_path,
):
    """Plot a Pareto front and save it in PNG and PDF formats."""

    plt.figure(figsize=(9, 6))

    plt.scatter(
        data["makespan_min"],
        data["weighted_arrival"],
        s=65,
        alpha=0.8,
        label="Non-dominated solutions",
    )

    # Sort points for a clear visual connection.
    ordered = data.sort_values("makespan_min")

    plt.plot(
        ordered["makespan_min"],
        ordered["weighted_arrival"],
        linestyle="--",
        alpha=0.6,
    )

    plt.xlabel("Makespan (minutes)", fontsize=12)
    plt.ylabel("Weighted Arrival Time", fontsize=12)

    plt.title(title, fontsize=14)

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4,
    )

    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        output_path.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        output_path.with_suffix(".pdf"),
        bbox_inches="tight",
    )

    plt.close()


def analyze_pareto_front(results_dir):

    results_dir = Path(results_dir)

    input_file = results_dir / "pareto_solutions.csv"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Pareto file not found: {input_file}"
        )

    output_dir = results_dir / "analysis"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------
    # 1. Load experimental results
    # -------------------------------------------------

    data = pd.read_csv(input_file)

    required_columns = {
        "seed",
        "makespan_min",
        "weighted_arrival",
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("\n========== PARETO ANALYSIS ==========")

    print(f"Total stored rows: {len(data)}")
    print(f"Independent runs: {data['seed'].nunique()}")

    # -------------------------------------------------
    # 2. Analyze each independent run
    # -------------------------------------------------

    diagnostics = []
    per_run_fronts = []

    for seed, run_data in data.groupby("seed"):

        unique_objectives = run_data.drop_duplicates(
            subset=[
                "makespan_min",
                "weighted_arrival",
            ]
        )

        front = get_nondominated_solutions(
            run_data
        )

        per_run_fronts.append(front)

        diagnostics.append({
            "seed": seed,
            "stored_rows": len(run_data),
            "unique_objective_pairs": len(unique_objectives),
            "nondominated_objective_pairs": len(front),
        })

        print(
            f"\nSeed {seed}:"
            f"\n  Stored rows: {len(run_data)}"
            f"\n  Unique objective pairs: {len(unique_objectives)}"
            f"\n  Non-dominated objective pairs: {len(front)}"
        )

        plot_pareto_front(
            front,
            f"Pareto Front - Seed {seed}",
            output_dir / f"pareto_seed_{seed}",
        )

    # -------------------------------------------------
    # 3. Analyze pooled results from all runs
    # -------------------------------------------------

    pooled_front = get_nondominated_solutions(
        data
    )

    print("\n========== POOLED RESULTS ==========")

    print(f"Total stored rows: {len(data)}")

    print(
        "Unique objective pairs:",
        len(
            data.drop_duplicates(
                subset=[
                    "makespan_min",
                    "weighted_arrival",
                ]
            )
        ),
    )

    print(
        "Pooled non-dominated objective pairs:",
        len(pooled_front),
    )

    # -------------------------------------------------
    # 4. Save pooled Pareto front
    # -------------------------------------------------

    pooled_file = output_dir / "pooled_pareto_front.csv"

    pooled_front.to_csv(
        pooled_file,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------
    # 5. Plot pooled Pareto front
    # -------------------------------------------------

    plot_pareto_front(
        pooled_front,
        "Pooled Pareto Front - 10 Independent Runs",
        output_dir / "pooled_pareto_front",
    )

    # -------------------------------------------------
    # 6. Save diagnostic table
    # -------------------------------------------------

    diagnostics_df = pd.DataFrame(diagnostics)

    diagnostics_file = (
        output_dir / "pareto_diagnostics.csv"
    )

    diagnostics_df.to_csv(
        diagnostics_file,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------
    # 7. Display final summary
    # -------------------------------------------------

    print("\nGenerated analysis files:")

    for path in [
        pooled_file,
        diagnostics_file,
        output_dir / "pooled_pareto_front.png",
        output_dir / "pooled_pareto_front.pdf",
    ]:
        print(f"  {path}")

    print("\nAnalysis completed successfully.")


def analyze_generation_history(results_dir):

    results_dir = Path(results_dir)

    input_file = results_dir / "generation_history.csv"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Generation history not found: {input_file}"
        )

    output_dir = results_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    history = pd.read_csv(input_file)

    required_columns = {
        "seed",
        "generation",
        "best_makespan",
        "best_weighted_arrival",
        "pareto_size",
        "unique_route_structures",
    }

    missing = required_columns - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing history columns: {missing}"
        )

    # -------------------------------------------------
    # 1. Aggregate independent runs by generation
    # -------------------------------------------------

    metrics = [
        "best_makespan",
        "best_weighted_arrival",
        "pareto_size",
        "unique_route_structures",
    ]

    grouped = (
        history
        .groupby("generation")[metrics]
        .agg(["mean", "std"])
    )

    grouped.columns = [
        f"{metric}_{stat}"
        for metric, stat in grouped.columns
    ]

    grouped = grouped.reset_index()

    grouped.to_csv(
        output_dir / "generation_aggregate.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------
    # 2. Plot convergence of both objectives
    # -------------------------------------------------

    objective_plots = [
        (
            "best_makespan",
            "Best Makespan (minutes)",
            "Convergence - Makespan",
            "convergence_makespan",
        ),
        (
            "best_weighted_arrival",
            "Best Weighted Arrival Time",
            "Convergence - Weighted Arrival Time",
            "convergence_weighted_arrival",
        ),
    ]

    for metric, ylabel, title, filename in objective_plots:

        x = grouped["generation"].to_numpy()
        mean = grouped[f"{metric}_mean"].to_numpy()
        std = grouped[f"{metric}_std"].fillna(0).to_numpy()

        plt.figure(figsize=(9, 6))

        plt.plot(
            x,
            mean,
            linewidth=2,
            label="Mean across 10 runs",
        )

        plt.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.2,
            label="±1 standard deviation",
        )

        plt.xlabel("Generation")
        plt.ylabel(ylabel)
        plt.title(title)

        plt.grid(
            True,
            linestyle="--",
            alpha=0.4,
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{filename}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            output_dir / f"{filename}.pdf",
            bbox_inches="tight",
        )

        plt.close()

    # -------------------------------------------------
    # 3. Plot route diversity
    # -------------------------------------------------

    x = grouped["generation"].to_numpy()

    mean = grouped[
        "unique_route_structures_mean"
    ].to_numpy()

    std = grouped[
        "unique_route_structures_std"
    ].fillna(0).to_numpy()

    plt.figure(figsize=(9, 6))

    plt.plot(
        x,
        mean,
        linewidth=2,
        label="Mean unique route structures",
    )

    plt.fill_between(
        x,
        np.maximum(0, mean - std),
        mean + std,
        alpha=0.2,
        label="±1 standard deviation",
    )

    plt.xlabel("Generation")
    plt.ylabel("Number of unique route structures")
    plt.title("Route Diversity Across Generations")

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4,
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "route_diversity.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        output_dir / "route_diversity.pdf",
        bbox_inches="tight",
    )

    plt.close()

    # -------------------------------------------------
    # 4. Plot Pareto rank-0 population size
    # -------------------------------------------------

    mean = grouped["pareto_size_mean"].to_numpy()
    std = grouped["pareto_size_std"].fillna(0).to_numpy()

    plt.figure(figsize=(9, 6))

    plt.plot(
        x,
        mean,
        linewidth=2,
        label="Mean rank-0 population size",
    )

    plt.fill_between(
        x,
        np.maximum(0, mean - std),
        mean + std,
        alpha=0.2,
        label="±1 standard deviation",
    )

    plt.xlabel("Generation")
    plt.ylabel("Number of rank-0 individuals")
    plt.title("Rank-0 Population Size Across Generations")

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4,
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "pareto_population_size.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        output_dir / "pareto_population_size.pdf",
        bbox_inches="tight",
    )

    plt.close()

    print("\n========== GENERATION ANALYSIS ==========")

    print(f"Generation records: {len(history)}")
    print(f"Independent runs: {history['seed'].nunique()}")

    print("\nGenerated files:")

    for filename in [
        "generation_aggregate.csv",
        "convergence_makespan.png",
        "convergence_weighted_arrival.png",
        "route_diversity.png",
        "pareto_population_size.png",
    ]:
        print(f"  {output_dir / filename}")

    print("\nGeneration analysis completed.")


def plot_individual_run_diversity(results_dir):

    results_dir = Path(results_dir)

    input_file = results_dir / "generation_history.csv"

    history = pd.read_csv(input_file)

    output_dir = results_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 7))

    for seed, run_data in history.groupby("seed"):

        run_data = run_data.sort_values("generation")

        plt.plot(
            run_data["generation"],
            run_data["unique_route_structures"],
            linewidth=1.5,
            alpha=0.8,
            label=f"Seed {seed}",
        )

    plt.xlabel("Generation")
    plt.ylabel("Unique Route Structures")

    plt.title(
        "Route Diversity Across Independent Runs"
    )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4,
    )

    plt.legend(
        ncol=2,
        fontsize=9,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "individual_run_diversity.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        output_dir / "individual_run_diversity.pdf",
        bbox_inches="tight",
    )

    plt.close()

    print(
        "\nIndividual run diversity plot generated."
    )

def main():

    parser = argparse.ArgumentParser(
        description="Analyze NSGA-II Pareto solutions."
    )

    parser.add_argument(
        "--results-dir",
        default="results/baseline/n10",
        help="Directory containing experimental results.",
    )

    args = parser.parse_args()

    analyze_pareto_front(
        args.results_dir
    )
    analyze_generation_history(
    args.results_dir
    )
    plot_individual_run_diversity(
    args.results_dir
    )

    


if __name__ == "__main__":
    main()
