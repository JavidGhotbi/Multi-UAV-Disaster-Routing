
import csv
import json
import statistics
import time
from pathlib import Path

from src.problem import Problem
from src.algorithms.nsga2 import run_nsga2


def canonicalize_routes(solution):
    """
    Create a route representation independent of drone IDs.

    Trip order and point order inside each trip are preserved.
    Only the ordering of drones is ignored.
    """

    drone_routes = []

    for trips in solution.routes.values():
        drone_route = tuple(
            tuple(trip)
            for trip in trips
        )
        drone_routes.append(drone_route)

    return tuple(sorted(drone_routes))


def main():
    # -------------------------------------------------
    # 1. Experiment configuration
    # -------------------------------------------------

    seeds = list(range(10))

    population_size = 50
    generations = 100
    crossover_rate = 0.9
    mutation_rate = 0.1

    problem = Problem.from_json(
        "data/instances/instance_medium.json"
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    pareto_rows = []
    run_rows = []

    # -------------------------------------------------
    # 2. Run NSGA-II with different random seeds
    # -------------------------------------------------

    for run_number, seed in enumerate(seeds, start=1):

        print(
            f"\nRunning medium experiment "
            f"{run_number}/{len(seeds)} "
            f"(seed={seed})..."
        )

        import gc

        gc.collect()

        start_time = time.perf_counter()

        result = run_nsga2(
            problem,
            population_size=population_size,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            seed=seed,
            track_diversity=False,
        )

        runtime_seconds = time.perf_counter() - start_time

        pareto_front = result["pareto_front"]

        if not pareto_front:
            raise RuntimeError(
                f"Empty Pareto front for seed {seed}."
            )

        makespan_values = [
            float(individual["objectives"][0])
            for individual in pareto_front
        ]

        weighted_arrival_values = [
            float(individual["objectives"][1])
            for individual in pareto_front
        ]

        best_makespan = min(makespan_values)
        best_weighted_arrival = min(weighted_arrival_values)

        # -------------------------------------------------
        # 3. Measure solution diversity
        # -------------------------------------------------

        unique_route_structures = set()
        unique_objective_pairs = set()

        for individual in pareto_front:

            solution = individual["solution"]

            canonical_routes = canonicalize_routes(solution)

            route_key = json.dumps(
                canonical_routes,
                separators=(",", ":"),
            )

            unique_route_structures.add(route_key)

            objective_pair = (
                round(float(individual["objectives"][0]), 10),
                round(float(individual["objectives"][1]), 10),
            )

            unique_objective_pairs.add(objective_pair)

        # -------------------------------------------------
        # 4. Save every Pareto solution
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

            canonical_routes = canonicalize_routes(
                individual["solution"]
            )

            pareto_rows.append({
                "seed": seed,
                "solution_index": solution_index,
                "makespan_min": makespan,
                "weighted_arrival": weighted_arrival,
                "total_energy_wh": individual["total_energy_wh"],
                "routes": json.dumps(routes),
                "canonical_routes": json.dumps(canonical_routes),
            })

        # -------------------------------------------------
        # 5. Save summary of this run
        # -------------------------------------------------

        run_rows.append({
            "seed": seed,
            "pareto_size": len(pareto_front),
            "unique_route_structures": len(unique_route_structures),
            "unique_objective_pairs": len(unique_objective_pairs),
            "best_makespan_min": best_makespan,
            "best_weighted_arrival": best_weighted_arrival,
            "runtime_seconds": runtime_seconds,
        })

        print(f"  Pareto size: {len(pareto_front)}")
        print(
            f"  Unique route structures: "
            f"{len(unique_route_structures)}"
        )
        print(
            f"  Unique objective pairs: "
            f"{len(unique_objective_pairs)}"
        )
        print(f"  Best Makespan: {best_makespan:.2f}")
        print(
            f"  Best Weighted Arrival: "
            f"{best_weighted_arrival:.2f}"
        )
        print(f"  Runtime: {runtime_seconds:.2f} seconds")

    # -------------------------------------------------
    # 6. Export Pareto solutions
    # -------------------------------------------------

    pareto_file = (
        results_dir / "nsga2_medium_pareto_solutions.csv"
    )

    with pareto_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        fieldnames = [
            "seed",
            "solution_index",
            "makespan_min",
            "weighted_arrival",
            "total_energy_wh",
            "routes",
            "canonical_routes",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(pareto_rows)

    # -------------------------------------------------
    # 7. Export per-run summary
    # -------------------------------------------------

    run_file = (
        results_dir / "nsga2_medium_run_summary.csv"
    )

    with run_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        fieldnames = [
            "seed",
            "pareto_size",
            "unique_route_structures",
            "unique_objective_pairs",
            "best_makespan_min",
            "best_weighted_arrival",
            "runtime_seconds",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(run_rows)

    # -------------------------------------------------
    # 8. Calculate aggregate statistics
    # -------------------------------------------------

    metric_names = [
        "pareto_size",
        "unique_route_structures",
        "unique_objective_pairs",
        "best_makespan_min",
        "best_weighted_arrival",
        "runtime_seconds",
    ]

    aggregate_rows = []

    for metric_name in metric_names:

        values = [
            row[metric_name]
            for row in run_rows
        ]

        aggregate_rows.append({
            "metric": metric_name,
            "mean": statistics.mean(values),
            "std": statistics.stdev(values),
            "min": min(values),
            "max": max(values),
        })

    aggregate_file = (
        results_dir / "nsga2_medium_aggregate_summary.csv"
    )

    with aggregate_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        fieldnames = [
            "metric",
            "mean",
            "std",
            "min",
            "max",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(aggregate_rows)

    # -------------------------------------------------
    # 9. Display final summary
    # -------------------------------------------------

    print("\n========== MEDIUM EXPERIMENTS COMPLETED ==========")

    print(f"Number of runs: {len(seeds)}")
    print(f"Total Pareto solutions: {len(pareto_rows)}")

    print("\nAggregate statistics:")

    for row in aggregate_rows:
        print(
            f"\n{row['metric']}:"
            f"\n  Mean: {row['mean']:.4f}"
            f"\n  Std:  {row['std']:.4f}"
            f"\n  Min:  {row['min']:.4f}"
            f"\n  Max:  {row['max']:.4f}"
        )

    print("\nGenerated files:")
    print(f"  {pareto_file}")
    print(f"  {run_file}")
    print(f"  {aggregate_file}")


if __name__ == "__main__":
    main()
