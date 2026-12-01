
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from src.problem import Problem
from src.algorithms.nsga2 import run_nsga2


def get_canonical_route_key(solution):
    """
    Create a route key independent of drone IDs.
    Trip order and point order are preserved.
    """
    drone_routes = []

    for trips in solution.routes.values():
        drone_route = tuple(
            tuple(trip)
            for trip in trips
        )
        drone_routes.append(drone_route)

    return tuple(sorted(drone_routes))


def get_unique_objective_count(individuals):
    """Count unique objective pairs."""
    return len({
        (
            round(float(ind["objectives"][0]), 10),
            round(float(ind["objectives"][1]), 10),
        )
        for ind in individuals
    })


def save_csv(file_path, rows, fieldnames):
    """Save a list of dictionaries to CSV."""
    with file_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def calculate_aggregate_statistics(run_rows):
    """Calculate descriptive statistics across independent runs."""

    metric_names = [
        "best_makespan_min",
        "best_weighted_arrival",
        "pareto_size",
        "unique_pareto_routes",
        "unique_pareto_objective_pairs",
        "runtime_seconds",
    ]

    aggregate_rows = []

    for metric_name in metric_names:
        values = [
            float(row[metric_name])
            for row in run_rows
        ]

        aggregate_rows.append({
            "metric": metric_name,
            "mean": statistics.mean(values),
            "std": statistics.stdev(values),
            "min": min(values),
            "max": max(values),
        })

    return aggregate_rows


def main():

    # -------------------------------------------------
    # 1. Command-line configuration
    # -------------------------------------------------

    parser = argparse.ArgumentParser(
        description="Run repeated NSGA-II experiments."
    )

    parser.add_argument(
        "--instance",
        default="data/instances/instance_small.json",
        help="Path to the JSON problem instance.",
    )

    parser.add_argument(
        "--experiment",
        default="baseline",
        help="Experiment category, e.g. baseline or ablation.",
    )

    args = parser.parse_args()

    instance_path = Path(args.instance)

    if not instance_path.exists():
        raise FileNotFoundError(
            f"Instance file not found: {instance_path}"
        )

    # -------------------------------------------------
    # 2. Algorithm configuration
    # -------------------------------------------------

    seeds = list(range(10))

    population_size = 50
    generations = 100
    crossover_rate = 0.9
    mutation_rate = 0.1

    problem = Problem.from_json(instance_path)

    # Read original instance parameters for documentation.
    with instance_path.open("r", encoding="utf-8") as file:
        instance_data = json.load(file)

    num_points = problem.num_points

    results_dir = (
        Path("results")
        / args.experiment
        / f"n{num_points}"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pareto_rows = []
    run_rows = []
    history_rows = []

    # -------------------------------------------------
    # 3. Save experiment configuration
    # -------------------------------------------------

    experiment_config = {
        "experiment": args.experiment,
        "instance_path": str(instance_path),
        "instance_parameters": instance_data["parameters"],
        "algorithm_parameters": {
            "population_size": population_size,
            "generations": generations,
            "crossover_rate": crossover_rate,
            "mutation_rate": mutation_rate,
            "decoder": "deterministic",
            "track_diversity": True,
            "preserve_route_diversity": True,
            "inject_immigrants": False,
        },
        "seeds": seeds,
    }

    config_file = results_dir / "experiment_config.json"

    with config_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            experiment_config,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # -------------------------------------------------
    # 4. Run independent experiments
    # -------------------------------------------------

    for run_number, seed in enumerate(seeds, start=1):

        print(
            f"\nRunning experiment "
            f"{run_number}/{len(seeds)} "
            f"(seed={seed})..."
        )

        start_time = time.perf_counter()

        result = run_nsga2(
            problem,
            population_size=population_size,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            seed=seed,
            track_diversity=True,
            preserve_route_diversity=True,
            inject_immigrants=False,
        )
        runtime_seconds = time.perf_counter() - start_time

        pareto_front = result["pareto_front"]
        history = result["history"]

        makespan_values = [
            individual["objectives"][0]
            for individual in pareto_front
        ]

        weighted_arrival_values = [
            individual["objectives"][1]
            for individual in pareto_front
        ]

        unique_routes = {
            get_canonical_route_key(ind["solution"])
            for ind in pareto_front
        }

        unique_objectives = get_unique_objective_count(
            pareto_front
        )

        best_makespan = min(makespan_values)
        best_weighted_arrival = min(weighted_arrival_values)

        # -------------------------------------------------
        # 5. Save all final Pareto solutions
        # -------------------------------------------------

        for solution_index, individual in enumerate(
            pareto_front,
            start=1,
        ):

            makespan, weighted_arrival = individual["objectives"]

            routes = {
                str(drone_id): trips
                for drone_id, trips
                in individual["solution"].routes.items()
            }

            pareto_rows.append({
                "seed": seed,
                "solution_index": solution_index,
                "makespan_min": makespan,
                "weighted_arrival": weighted_arrival,
                "total_energy_wh": individual["total_energy_wh"],
                "routes": json.dumps(
                    routes,
                    ensure_ascii=False,
                ),
            })

        # -------------------------------------------------
        # 6. Save generation history
        # -------------------------------------------------

        for generation_stats in history:

            history_rows.append({
                "seed": seed,
                **generation_stats,
            })

        # -------------------------------------------------
        # 7. Save per-run summary
        # -------------------------------------------------

        run_rows.append({
            "seed": seed,
            "pareto_size": len(pareto_front),
            "unique_pareto_routes": len(unique_routes),
            "unique_pareto_objective_pairs": unique_objectives,
            "best_makespan_min": best_makespan,
            "best_weighted_arrival": best_weighted_arrival,
            "runtime_seconds": runtime_seconds,
        })

        print(f"  Pareto size: {len(pareto_front)}")
        print(f"  Unique routes: {len(unique_routes)}")
        print(f"  Best Makespan: {best_makespan:.2f}")
        print(
            f"  Best Weighted Arrival: "
            f"{best_weighted_arrival:.2f}"
        )
        print(f"  Runtime: {runtime_seconds:.2f} seconds")

    # -------------------------------------------------
    # 8. Export Pareto solutions
    # -------------------------------------------------

    pareto_file = results_dir / "pareto_solutions.csv"

    save_csv(
        pareto_file,
        pareto_rows,
        [
            "seed",
            "solution_index",
            "makespan_min",
            "weighted_arrival",
            "total_energy_wh",
            "routes",
        ],
    )

    # -------------------------------------------------
    # 9. Export per-run summary
    # -------------------------------------------------

    summary_file = results_dir / "runs_summary.csv"

    save_csv(
        summary_file,
        run_rows,
        [
            "seed",
            "pareto_size",
            "unique_pareto_routes",
            "unique_pareto_objective_pairs",
            "best_makespan_min",
            "best_weighted_arrival",
            "runtime_seconds",
        ],
    )

    # -------------------------------------------------
    # 10. Export generation history
    # -------------------------------------------------

    history_file = results_dir / "generation_history.csv"

    history_fields = [
        "seed",
        "generation",
        "best_makespan",
        "best_weighted_arrival",
        "pareto_size",
        "unique_route_structures",
        "unique_objective_pairs",
        "unique_offspring_routes",
        "unique_combined_routes",
        "generation_evaluations",
        "total_evaluations",
    ]

    save_csv(
        history_file,
        history_rows,
        history_fields,
    )

    # -------------------------------------------------
    # 11. Calculate aggregate statistics
    # -------------------------------------------------

    aggregate_rows = calculate_aggregate_statistics(
        run_rows
    )

    aggregate_file = results_dir / "aggregate_summary.csv"

    save_csv(
        aggregate_file,
        aggregate_rows,
        [
            "metric",
            "mean",
            "std",
            "min",
            "max",
        ],
    )

    # -------------------------------------------------
    # 12. Display final summary
    # -------------------------------------------------

    print("\n========== EXPERIMENTS COMPLETED ==========")

    print(f"Instance: {instance_path}")
    print(f"Number of points: {num_points}")
    print(f"Number of drones: {problem.num_drones}")
    print(f"Number of runs: {len(seeds)}")
    print(f"Total Pareto solutions: {len(pareto_rows)}")

    print("\nGenerated files:")

    for file_path in [
        config_file,
        summary_file,
        pareto_file,
        history_file,
        aggregate_file,
    ]:
        print(f"  {file_path}")

    print("\nAggregate statistics:")

    for row in aggregate_rows:
        print(
            f"\n{row['metric']}:"
            f"\n  Mean: {row['mean']:.4f}"
            f"\n  Std:  {row['std']:.4f}"
            f"\n  Min:  {row['min']:.4f}"
            f"\n  Max:  {row['max']:.4f}"
        )


if __name__ == "__main__":
    main()
