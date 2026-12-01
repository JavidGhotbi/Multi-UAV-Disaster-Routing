
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from src.problem import Problem
from src.algorithms.nsga2 import run_nsga2


CONFIGURATIONS = {
    "standard": {
        "preserve_route_diversity": False,
        "inject_immigrants": False,
    },
    "uniqueness_only": {
        "preserve_route_diversity": True,
        "inject_immigrants": False,
    },
    "full_diversity": {
        "preserve_route_diversity": True,
        "inject_immigrants": True,
    },
}


def canonical_route_key(solution):
    drone_routes = []

    for trips in solution.routes.values():
        drone_routes.append(
            tuple(tuple(trip) for trip in trips)
        )

    return tuple(sorted(drone_routes))


def unique_objective_count(individuals):
    return len({
        (
            round(float(ind["objectives"][0]), 10),
            round(float(ind["objectives"][1]), 10),
        )
        for ind in individuals
    })


def save_csv(path, rows, fields):

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)


def aggregate_statistics(run_rows):

    metrics = [
        "best_makespan_min",
        "best_weighted_arrival",
        "pareto_size",
        "unique_pareto_routes",
        "unique_pareto_objective_pairs",
        "total_evaluations",
        "runtime_seconds",
    ]

    rows = []

    for metric in metrics:

        values = [
            float(row[metric])
            for row in run_rows
        ]

        rows.append({
            "metric": metric,
            "mean": statistics.mean(values),
            "std": statistics.stdev(values),
            "min": min(values),
            "max": max(values),
        })

    return rows


def run_configuration(
    problem,
    instance_path,
    experiment_dir,
    configuration_name,
    configuration,
    seeds,
    population_size,
    generations,
    crossover_rate,
    mutation_rate,
    max_evaluations,
):

    output_dir = experiment_dir / configuration_name
    output_dir.mkdir(parents=True, exist_ok=True)

    pareto_rows = []
    run_rows = []
    history_rows = []

    print("\n" + "=" * 65)
    print(f"CONFIGURATION: {configuration_name}")
    print("=" * 65)

    # -------------------------------------------------
    # Save configuration
    # -------------------------------------------------

    config_data = {
        "configuration": configuration_name,
        "instance": str(instance_path),
        "algorithm_parameters": {
            "population_size": population_size,
            "generations": generations,
            "crossover_rate": crossover_rate,
            "mutation_rate": mutation_rate,
            "decoder": "deterministic",

            "track_diversity": True,
            **configuration,
        },
        "seeds": seeds,
    }

    with (output_dir / "experiment_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # -------------------------------------------------
    # Independent runs
    # -------------------------------------------------

    for run_number, seed in enumerate(seeds, start=1):

        print(
            f"\nRun {run_number}/{len(seeds)} "
            f"(seed={seed})"
        )

        start = time.perf_counter()

        result = run_nsga2(
            problem,
            population_size=population_size,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            seed=seed,
            track_diversity=True,
            preserve_route_diversity=(
                configuration["preserve_route_diversity"]
            ),
            inject_immigrants=(
                configuration["inject_immigrants"]
            ),
            max_evaluations=max_evaluations,
        )

        runtime = time.perf_counter() - start

        pareto_front = result["pareto_front"]

        # ---------------------------------------------
        # Objective and route metrics
        # ---------------------------------------------

        makespan_values = [
            ind["objectives"][0]
            for ind in pareto_front
        ]

        weighted_values = [
            ind["objectives"][1]
            for ind in pareto_front
        ]

        unique_routes = {
            canonical_route_key(ind["solution"])
            for ind in pareto_front
        }

        unique_objectives = unique_objective_count(
            pareto_front
        )

        best_makespan = min(makespan_values)
        best_weighted = min(weighted_values)

        # ---------------------------------------------
        # Save Pareto solutions
        # ---------------------------------------------

        for index, individual in enumerate(
            pareto_front,
            start=1,
        ):

            routes = {
                str(drone_id): trips
                for drone_id, trips
                in individual["solution"].routes.items()
            }

            pareto_rows.append({
                "seed": seed,
                "solution_index": index,
                "makespan_min": individual["objectives"][0],
                "weighted_arrival": individual["objectives"][1],
                "total_energy_wh": individual["total_energy_wh"],
                "routes": json.dumps(
                    routes,
                    ensure_ascii=False,
                ),
            })

        # ---------------------------------------------
        # Save generation history
        # ---------------------------------------------

        for stats in result["history"]:

            history_rows.append({
                "seed": seed,
                **stats,
            })

        # ---------------------------------------------
        # Save run summary
        # ---------------------------------------------

        run_rows.append({
            "seed": seed,
            "pareto_size": len(pareto_front),
            "unique_pareto_routes": len(unique_routes),
            "unique_pareto_objective_pairs": unique_objectives,
            "best_makespan_min": best_makespan,
            "best_weighted_arrival": best_weighted,
            "total_evaluations": result["total_evaluations"],
            "runtime_seconds": runtime,
        })

        print(f"  Pareto size: {len(pareto_front)}")
        print(f"  Unique routes: {len(unique_routes)}")
        print(f"  Best Makespan: {best_makespan:.4f}")
        print(f"  Best Weighted Arrival: {best_weighted:.4f}")
        print(
        f"  Total Evaluations: "
        f"{result['total_evaluations']}"
            )
        print(f"  Runtime: {runtime:.2f} seconds")

    # -------------------------------------------------
    # Export CSV files
    # -------------------------------------------------

    save_csv(
        output_dir / "pareto_solutions.csv",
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

    save_csv(
        output_dir / "runs_summary.csv",
        run_rows,
        [
            "seed",
            "pareto_size",
            "unique_pareto_routes",
            "unique_pareto_objective_pairs",
            "best_makespan_min",
            "best_weighted_arrival",
            "total_evaluations",
            "runtime_seconds",
        ]
    )

    save_csv(
        output_dir / "generation_history.csv",
        history_rows,
        [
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
        ],
    )

    aggregate_rows = aggregate_statistics(run_rows)

    save_csv(
        output_dir / "aggregate_summary.csv",
        aggregate_rows,
        [
            "metric",
            "mean",
            "std",
            "min",
            "max",
        ],
    )

    print(f"\nCompleted: {configuration_name}")
    print(f"Results saved in: {output_dir}")

    return run_rows


def main():

    parser = argparse.ArgumentParser(
        description="NSGA-II route diversity ablation study."
    )

    parser.add_argument(
        "--instance",
        default="data/instances/instance_small.json",
    )

    parser.add_argument(
        "--population",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--generations",
        type=int,
        default=150,
    )

    parser.add_argument(
        "--max-evaluations",
        type=int,
        default=6900,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    instance_path = Path(args.instance)

    if not instance_path.exists():
        raise FileNotFoundError(instance_path)

    problem = Problem.from_json(instance_path)

    seeds = list(range(args.runs))

    experiment_dir = (
        Path("results") / "ablation_equal_budget" / f"n{problem.num_points}"
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_summaries = []

    for name, configuration in CONFIGURATIONS.items():

        run_rows = run_configuration(
            problem=problem,
            instance_path=instance_path,
            experiment_dir=experiment_dir,
            configuration_name=name,
            configuration=configuration,
            seeds=seeds,
            population_size=args.population,
            generations=args.generations,
            crossover_rate=0.9,
            mutation_rate=0.1,
            max_evaluations=args.max_evaluations
        )

        for row in run_rows:

            all_summaries.append({
                "configuration": name,
                **row,
            })

    # -------------------------------------------------
    # Combined comparison table
    # -------------------------------------------------

    save_csv(
        experiment_dir / "ablation_comparison.csv",
        all_summaries,
        [
            "configuration",
            "seed",
            "pareto_size",
            "unique_pareto_routes",
            "unique_pareto_objective_pairs",
            "best_makespan_min",
            "best_weighted_arrival",
            "runtime_seconds",
            "total_evaluations",
        ],
    )

    print("\n" + "=" * 65)
    print("ABLATION STUDY COMPLETED")
    print("=" * 65)

    print(f"Instance: {instance_path}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print(f"Independent runs per configuration: {len(seeds)}")
    print(f"Total runs: {len(CONFIGURATIONS) * len(seeds)}")

    print(
        f"\nCombined results: "
        f"{experiment_dir / 'ablation_comparison.csv'}"
    )


if __name__ == "__main__":
    main()
