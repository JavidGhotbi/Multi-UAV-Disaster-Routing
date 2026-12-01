
import csv
import gc
import json
import statistics
import time
from pathlib import Path

from src.problem import Problem
from src.algorithms.nsga2 import run_nsga2


def canonicalize_routes(solution):
    """Create a route key independent of drone IDs."""
    drone_routes = []

    for trips in solution.routes.values():
        drone_routes.append(
            tuple(tuple(trip) for trip in trips)
        )

    return tuple(sorted(drone_routes))


def run_experiment(problem, method, seed, config):
    preserve = method == "route_diversity"

    gc.collect()
    start_time = time.perf_counter()

    result = run_nsga2(
        problem,
        population_size=config["population_size"],
        generations=config["generations"],
        crossover_rate=config["crossover_rate"],
        mutation_rate=config["mutation_rate"],
        seed=seed,
        track_diversity=False,
        randomized_decoder=False,
        preserve_route_diversity=preserve,
    )

    runtime = time.perf_counter() - start_time

    pareto_front = result["pareto_front"]
    population = result["population"]

    if not pareto_front:
        raise RuntimeError(
            f"Empty Pareto front: {method}, seed={seed}"
        )

    makespans = [
        float(ind["objectives"][0])
        for ind in pareto_front
    ]

    weighted_arrivals = [
        float(ind["objectives"][1])
        for ind in pareto_front
    ]

    pareto_routes = set()
    pareto_objectives = set()
    pareto_rows = []

    for index, individual in enumerate(pareto_front, start=1):
        solution = individual["solution"]
        canonical = canonicalize_routes(solution)

        route_key = json.dumps(
            canonical,
            separators=(",", ":"),
        )

        pareto_routes.add(route_key)

        objective_pair = (
            round(float(individual["objectives"][0]), 10),
            round(float(individual["objectives"][1]), 10),
        )
        pareto_objectives.add(objective_pair)

        routes = {
            str(drone_id): trips
            for drone_id, trips in solution.routes.items()
        }

        pareto_rows.append({
            "method": method,
            "seed": seed,
            "solution_index": index,
            "makespan_min": individual["objectives"][0],
            "weighted_arrival": individual["objectives"][1],
            "total_energy_wh": individual["total_energy_wh"],
            "routes": json.dumps(routes),
            "canonical_routes": route_key,
        })

    population_routes = {
        canonicalize_routes(ind["solution"])
        for ind in population
    }

    summary = {
        "method": method,
        "seed": seed,
        "pareto_size": len(pareto_front),
        "unique_pareto_routes": len(pareto_routes),
        "unique_pareto_objectives": len(pareto_objectives),
        "unique_population_routes": len(population_routes),
        "best_makespan_min": min(makespans),
        "best_weighted_arrival": min(weighted_arrivals),
        "runtime_seconds": runtime,
    }

    print(
        f"  Pareto size: {summary['pareto_size']}"
        f" | Unique Pareto routes: {summary['unique_pareto_routes']}"
        f" | Unique population routes: {summary['unique_population_routes']}"
    )
    print(
        f"  Best Makespan: {summary['best_makespan_min']:.2f}"
        f" | Best Weighted Arrival: {summary['best_weighted_arrival']:.2f}"
        f" | Runtime: {runtime:.2f}s"
    )

    return summary, pareto_rows


def write_csv(path, rows, fields):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    seeds = list(range(10))

    config = {
        "population_size": 50,
        "generations": 100,
        "crossover_rate": 0.9,
        "mutation_rate": 0.1,
    }

    problem = Problem.from_json(
        "data/instances/instance_medium.json"
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    methods = ["standard", "route_diversity"]

    run_rows = []
    pareto_rows = []

    for method in methods:
        print("\n" + "=" * 60)
        print(f"METHOD: {method.upper()}")
        print("=" * 60)

        for run_number, seed in enumerate(seeds, start=1):
            print(f"\nRun {run_number}/10 (seed={seed})")

            summary, current_rows = run_experiment(
                problem,
                method,
                seed,
                config,
            )

            run_rows.append(summary)
            pareto_rows.extend(current_rows)

    metric_names = [
        "pareto_size",
        "unique_pareto_routes",
        "unique_pareto_objectives",
        "unique_population_routes",
        "best_makespan_min",
        "best_weighted_arrival",
        "runtime_seconds",
    ]

    aggregate_rows = []

    for method in methods:
        method_rows = [
            row for row in run_rows
            if row["method"] == method
        ]

        for metric in metric_names:
            values = [row[metric] for row in method_rows]

            aggregate_rows.append({
                "method": method,
                "metric": metric,
                "mean": statistics.mean(values),
                "std": statistics.stdev(values),
                "min": min(values),
                "max": max(values),
            })

    write_csv(
        results_dir / "nsga2_route_diversity_runs.csv",
        run_rows,
        [
            "method",
            "seed",
            "pareto_size",
            "unique_pareto_routes",
            "unique_pareto_objectives",
            "unique_population_routes",
            "best_makespan_min",
            "best_weighted_arrival",
            "runtime_seconds",
        ],
    )

    write_csv(
        results_dir / "nsga2_route_diversity_pareto.csv",
        pareto_rows,
        [
            "method",
            "seed",
            "solution_index",
            "makespan_min",
            "weighted_arrival",
            "total_energy_wh",
            "routes",
            "canonical_routes",
        ],
    )

    write_csv(
        results_dir / "nsga2_route_diversity_aggregate.csv",
        aggregate_rows,
        ["method", "metric", "mean", "std", "min", "max"],
    )

    print("\n" + "=" * 60)
    print("ROUTE DIVERSITY EXPERIMENTS COMPLETED")
    print("=" * 60)

    for row in aggregate_rows:
        print(
            f"{row['method']:15s} | {row['metric']:28s} | "
            f"mean={row['mean']:.4f} | std={row['std']:.4f}"
        )

    print("\nGenerated files:")
    print("  results/nsga2_route_diversity_runs.csv")
    print("  results/nsga2_route_diversity_pareto.csv")
    print("  results/nsga2_route_diversity_aggregate.csv")


if __name__ == "__main__":
    main()

