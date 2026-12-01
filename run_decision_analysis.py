
import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


CONFIGURATIONS = [
    "standard",
    "uniqueness_only",
    "full_diversity",
]


def load_pooled_front(results_dir):
    path = results_dir / "pareto_solutions.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    data = pd.read_csv(path)

    required = {
        "seed",
        "solution_index",
        "makespan_min",
        "weighted_arrival",
        "total_energy_wh",
        "routes",
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )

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


def select_solutions(front, ideal, nadir):
    result = []

    # Preference 1: minimum Makespan
    first = front.sort_values(
        ["makespan_min", "weighted_arrival"]
    ).iloc[0].copy()

    first["preference"] = "makespan_priority"
    first["selection_score"] = 0.0
    result.append(first)

    # Preference 2: minimum Weighted Arrival
    second = front.sort_values(
        ["weighted_arrival", "makespan_min"]
    ).iloc[0].copy()

    second["preference"] = "weighted_arrival_priority"
    second["selection_score"] = 0.0
    result.append(second)

    # Preference 3: balanced solution
    f1_range = max(nadir[0] - ideal[0], 1e-12)
    f2_range = max(nadir[1] - ideal[1], 1e-12)

    z1 = (
        front["makespan_min"].to_numpy() - ideal[0]
    ) / f1_range

    z2 = (
        front["weighted_arrival"].to_numpy() - ideal[1]
    ) / f2_range

    scores = (z1 ** 2 + z2 ** 2) ** 0.5

    balanced = front.iloc[
        scores.argmin()
    ].copy()

    balanced["preference"] = "balanced"
    balanced["selection_score"] = float(scores.min())
    result.append(balanced)

    return result


def plot_drone_routes(
    solution,
    coordinates,
    output_path,
    title,
):
    fig, ax = plt.subplots(figsize=(11, 9))

    xs = [point[0] for point in coordinates[1:]]
    ys = [point[1] for point in coordinates[1:]]

    ax.scatter(
        xs,
        ys,
        s=22,
        marker="o",
        label="Demand points",
        zorder=3,
    )

    depot_x, depot_y = coordinates[0]

    ax.scatter(
        [depot_x],
        [depot_y],
        s=180,
        marker="*",
        label="Depot",
        zorder=5,
    )

    routes = json.loads(solution["routes"])

    for drone_id in sorted(routes, key=int):
        route_x = []
        route_y = []

        for trip in routes[drone_id]:
            path = [0] + trip + [0]

            for node in path:
                route_x.append(coordinates[node][0])
                route_y.append(coordinates[node][1])

            # Break the line between consecutive trips.
            route_x.append(None)
            route_y.append(None)

        ax.plot(
            route_x,
            route_y,
            marker=".",
            markersize=4,
            linewidth=1.2,
            label=f"Drone {drone_id}",
        )

    ax.set_xlabel("X coordinate (km)")
    ax.set_ylabel("Y coordinate (km)")
    ax.set_title(title)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.35,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_path.with_suffix(".pdf"),
        bbox_inches="tight",
    )

    plt.close(fig)


def run_analysis(num_points):
    base = Path("results") / "ablation_equal_budget"

    instance_path = (
        Path("data")
        / "instances"
        / f"instance_{'small' if num_points == 10 else num_points}.json"
    )

    with instance_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        instance = json.load(file)

    coordinates = instance["coordinates"]

    fronts = {}

    for configuration in CONFIGURATIONS:
        results_dir = (
            base
            / f"n{num_points}"
            / configuration
        )

        fronts[configuration] = load_pooled_front(
            results_dir
        )

    # Shared empirical ideal and nadir across configurations.
    all_solutions = pd.concat(
        fronts.values(),
        ignore_index=True,
    )

    ideal = (
        float(all_solutions["makespan_min"].min()),
        float(all_solutions["weighted_arrival"].min()),
    )

    nadir = (
        float(all_solutions["makespan_min"].max()),
        float(all_solutions["weighted_arrival"].max()),
    )

    output_dir = (
        Path("results")
        / "decision_analysis"
        / f"n{num_points}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_rows = []

    for configuration, front in fronts.items():
        selections = select_solutions(
            front,
            ideal,
            nadir,
        )

        for solution in selections:
            preference = solution["preference"]

            title = (
                f"{configuration} | {preference} | "
                f"n={num_points}"
            )

            output_path = (
                output_dir
                / f"{configuration}_{preference}"
            )

            plot_drone_routes(
                solution,
                coordinates,
                output_path,
                title,
            )

            selected_rows.append({
                "configuration": configuration,
                "preference": preference,
                "seed": int(solution["seed"]),
                "solution_index": int(
                    solution["solution_index"]
                ),
                "makespan_min": float(
                    solution["makespan_min"]
                ),
                "weighted_arrival": float(
                    solution["weighted_arrival"]
                ),
                "total_energy_wh": float(
                    solution["total_energy_wh"]
                ),
                "selection_score": float(
                    solution["selection_score"]
                ),
                "routes": solution["routes"],
            })

            print(
                f"{configuration:18s} "
                f"{preference:28s} "
                f"Makespan={solution['makespan_min']:.3f} "
                f"Weighted={solution['weighted_arrival']:.3f}"
            )

    summary = pd.DataFrame(selected_rows)

    summary.to_csv(
        output_dir / "decision_solutions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nDecision analysis completed.")
    print(f"Output directory: {output_dir}")
    print(f"Selected solutions: {len(summary)}")


def main():
    parser = argparse.ArgumentParser(
        description="Decision-maker analysis of NSGA-II Pareto solutions."
    )

    parser.add_argument(
        "--n",
        type=int,
        choices=[10, 40, 80],
        default=80,
    )

    args = parser.parse_args()
    run_analysis(args.n)


if __name__ == "__main__":
    main()
