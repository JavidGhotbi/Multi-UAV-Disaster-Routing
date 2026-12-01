
import csv
import gc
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
    """

    drone_routes = []

    for trips in solution.routes.values():
        drone_route = tuple(
            tuple(trip)
            for trip in trips
        )
        drone_routes.append(drone_route)

    return tuple(sorted(drone_routes))


def run_experiment(problem, method, seed, config):
    """
    Run one NSGA-II experiment using the selected decoder.
    """

    randomized = method == "randomized"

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
        randomized_decoder=randomized,
        decoder_alpha=config["decoder_alpha"],
    )

    runtime_seconds = time.perf_counter() - start_time

    pareto_front = result["pareto_front"]

    if not pareto_front:
        raise RuntimeError(
            f"Empty Pareto front: method={method}, seed={seed}"
        )

    makespan_values = [
        float(individual["objectives"][0])
        for individual in pareto_front
    ]

    weighted_arrival_values = [
        float(individual["objectives"][1])
        for individual in pareto_front
    ]

    unique_routes = set()
    unique_objectives = set()

    pareto_rows = []

    for solution_index, individual in enumerate(
        pareto_front,
        start=1,
    ):
        solution = individual["solution"]

        canonical_routes = canonicalize_routes(solution)

        route_key = json.dumps(
            canonical_routes,
            separators=(",", ":"),
        )

        unique_routes.add(route_key)

        objective_pair = (
            round(float(individual["objectives"][0]), 10),
            round(float(individual["objectives"][1]), 10),
        )

        unique_objectives.add(objective_pair)

        routes = {
            str(drone_id): trips
            for drone_id, trips in solution.routes.items()
        }

        pareto_rows.append({
            "method": method,
            "seed": seed,
            "solution_index": solution_index,
            "makespan_min": individual["objectives"][0],
            "weighted_arrival": individual["objectives"][1],
            "total_energy_wh": individual["total_energy_wh"],
            "routes": json.dumps(routes),
            "canonical_routes": route_key,
        })

    run_summary = {
        "method": method,
        "seed": seed,
        "pareto_size": len(pareto_front),
        "unique_route_structures": len(unique_routes),
        "unique_objective_pairs": len(unique_objectives),
        "best_makespan_min": min(makespan_values),
        "best_weighted_arrival": min(weighted_arrival_values),
        "runtime_seconds": runtime_seconds,
    }

    print(
        f"  Pareto size: {run_summary['pareto_size']}"
    )
    print(
        f"  Unique routes: "
        f"{run_summary['unique_route_structures']}"
    )
    print(
        f"  Unique objective pairs: "
        f"{run_summary['unique_objective_pairs']}"
    )
    print(
        f"  Best Makespan: "
        f"{run_summary['best_makespan_min']:.2f}"
    )
    print(
        f"  Best Weighted Arrival: "
        f"{run_summary['best_weighted_arrival']:.2f}"
    )
    print(
        f"  Runtime: {runtime_seconds:.2f} seconds"
    )

    return run_summary, pareto_rows


def calculate_aggregate_statistics(run_rows):
    """
    Calculate mean, standard deviation, minimum and maximum
    for each metric, separately for each decoder.
    """

    metric_names = [
        "pareto_size",
        "unique_route_structures",
        "unique_objective_pairs",
        "best_makespan_min",
        "best_weighted_arrival",
        "runtime_seconds",
    ]

    aggregate_rows = []

    methods = sorted({
        row["method"]
        for row in run_rows
    })

    for method in methods:

        method_rows = [
            row for row in run_rows
            if row["method"] == method
        ]

        for metric_name in metric_names:

            values = [
                row[metric_name]
                for row in method_rows
            ]

            aggregate_rows.append({
                "method": method,
                "metric": metric_name,
                "mean": statistics.mean(values),
                "std": (
                    statistics.stdev(values)
                    if len(values) > 1
                    else 0.0
                ),
                "min": min(values),
                "max": max(values),
            })

    return aggregate_rows


def write_csv(file_path, rows, fieldnames):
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


def main():

    # -------------------------------------------------
    # 1. Experiment configuration
    # -------------------------------------------------

    seeds = list(range(10))

    config = {
        "population_size": 50,
        "generations": 100,
        "crossover_rate": 0.9,
        "mutation_rate": 0.1,
        "decoder_alpha": 1.0,
    }

    problem = Problem.from_json(
        "data/instances/instance_medium.json"
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    methods = [
        "baseline",
        "randomized",
    ]

    run_rows = []
    pareto_rows = []

    # -------------------------------------------------
    # 2. Run both decoder configurations
    # -------------------------------------------------

    for method in methods:

        print("\n" + "=" * 55)
        print(f"DECODER: {method.upper()}")
        print("=" * 55)

        for run_number, seed in enumerate(seeds, start=1):

            print(
                f"\nRun {run_number}/{len(seeds)} "
                f"(seed={seed})"
            )

            run_summary, current_pareto_rows = run_experiment(
                problem,
                method,
                seed,
                config,
            )

            run_rows.append(run_summary)
            pareto_rows.extend(current_pareto_rows)

    # -------------------------------------------------
    # 3. Calculate aggregate statistics
    # -------------------------------------------------

    aggregate_rows = calculate_aggregate_statistics(
        run_rows
    )

    # -------------------------------------------------
    # 4. Export results to separate files
    # -------------------------------------------------

    pareto_file = (
        results_dir
        / "nsga2_decoder_comparison_pareto.csv"
    )

    run_file = (
        results_dir
        / "nsga2_decoder_comparison_runs.csv"
    )

    aggregate_file = (
        results_dir
        / "nsga2_decoder_comparison_aggregate.csv"
    )

    write_csv(
        pareto_file,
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
        run_file,
        run_rows,
        [
            "method",
            "seed",
            "pareto_size",
            "unique_route_structures",
            "unique_objective_pairs",
            "best_makespan_min",
            "best_weighted_arrival",
            "runtime_seconds",
        ],
    )

    write_csv(
        aggregate_file,
        aggregate_rows,
        [
            "method",
            "metric",
            "mean",
            "std",
            "min",
            "max",
        ],
    )

    # -------------------------------------------------
    # 5. Display aggregate comparison
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("DECODER COMPARISON COMPLETED")
    print("=" * 65)

    for method in methods:

        print(f"\n{method.upper()}")

        for row in aggregate_rows:

            if row["method"] != method:
                continue

            print(
                f"{row['metric']}: "
                f"mean={row['mean']:.4f}, "
                f"std={row['std']:.4f}, "
                f"min={row['min']:.4f}, "
                f"max={row['max']:.4f}"
            )

    print("\nGenerated files:")
    print(f"  {pareto_file}")
    print(f"  {run_file}")
    print(f"  {aggregate_file}")


if __name__ == "__main__":
    main()
