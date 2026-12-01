
import json
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent

CONFIGURATIONS = [
    ("standard", "Standard NSGA-II"),
    ("uniqueness_only", "Uniqueness Only"),
    ("full_diversity", "Full Diversity"),
]

INSTANCES = {
    10: "small",
    40: "40",
    80: "80",
}

PREFERENCE = "balanced"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "decision_analysis"
    / "route_graphs"
)


def load_instance(num_points):
    instance_name = INSTANCES[num_points]

    path = (
        ROOT
        / "data"
        / "instances"
        / f"instance_{instance_name}.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Instance file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        instance = json.load(file)

    return instance


def load_balanced_solution(num_points, configuration):
    path = (
        ROOT
        / "results"
        / "decision_analysis"
        / f"n{num_points}"
        / "decision_solutions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Decision solutions file not found: {path}"
        )

    data = pd.read_csv(path)

    selected = data[
        (data["configuration"] == configuration)
        & (data["preference"] == PREFERENCE)
    ]

    if len(selected) != 1:
        raise ValueError(
            f"Expected exactly one balanced solution for "
            f"{configuration}, n={num_points}; "
            f"found {len(selected)}."
        )

    return selected.iloc[0]


def validate_routes(routes, num_points):
    visited = []

    for drone_id, trips in routes.items():
        for trip in trips:
            if not trip:
                raise ValueError(
                    f"Empty trip found for UAV {drone_id}"
                )

            visited.extend(trip)

    expected = set(range(1, num_points + 1))
    actual = set(visited)

    duplicates = [
        node
        for node, count in Counter(visited).items()
        if count > 1
    ]

    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)

    if duplicates or missing or unexpected:
        raise ValueError(
            "Route validation failed:\n"
            f"Duplicates: {duplicates}\n"
            f"Missing points: {missing}\n"
            f"Unexpected points: {unexpected}"
        )


def draw_directed_edge(
    ax,
    start,
    end,
    color,
    curvature,
):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1.35,
        color=color,
        alpha=0.78,
        connectionstyle=f"arc3,rad={curvature}",
        shrinkA=11,
        shrinkB=11,
        zorder=1,
    )

    ax.add_patch(arrow)


def plot_configuration(
    ax,
    num_points,
    configuration,
    configuration_title,
    coordinates,
    routes,
):
    colors = plt.get_cmap("tab10").colors

    # Each point is assigned to exactly one UAV.
    point_owner = {}

    # Visit labels contain trip number and within-trip order.
    visit_labels = {}

    # Store all directed edges before drawing them.
    edges = []

    for drone_id in sorted(routes, key=int):
        drone_color = colors[int(drone_id) % len(colors)]

        for trip_index, trip in enumerate(
            routes[drone_id],
            start=1,
        ):
            path = [0] + trip + [0]

            for visit_index, node in enumerate(
                trip,
                start=1,
            ):
                point_owner[node] = drone_id
                visit_labels[node] = (
                    f"T{trip_index}.{visit_index}"
                )

            for start, end in zip(path[:-1], path[1:]):
                edges.append({
                    "start": start,
                    "end": end,
                    "color": drone_color,
                })

    # Count repeated directed edges so overlapping paths
    # can be separated using small curved arrows.
    edge_counts = Counter(
        (edge["start"], edge["end"])
        for edge in edges
    )

    edge_seen = defaultdict(int)

    for edge in edges:
        start = edge["start"]
        end = edge["end"]

        key = (start, end)
        occurrence = edge_seen[key]
        edge_seen[key] += 1

        total = edge_counts[key]

        if total == 1:
            curvature = 0.08 if start < end else -0.08
        else:
            curvature = (
                0.12 * (occurrence + 1)
                * (1 if start < end else -1)
            )

        draw_directed_edge(
            ax,
            coordinates[start],
            coordinates[end],
            edge["color"],
            curvature,
        )

    # Draw depot.
    depot_x, depot_y = coordinates[0]

    ax.scatter(
        depot_x,
        depot_y,
        s=300 if num_points == 10 else 190,
        marker="*",
        color="gold",
        edgecolors="black",
        linewidths=0.9,
        zorder=4,
    )

    ax.annotate(
        "DEPOT",
        (depot_x, depot_y),
        xytext=(0, 13),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        fontweight="bold",
        zorder=5,
    )

    # Draw demand points and their visit-order labels.
    for node in range(1, num_points + 1):
        x, y = coordinates[node]
        drone_id = point_owner[node]
        color = colors[int(drone_id) % len(colors)]

        ax.scatter(
            x,
            y,
            s=105 if num_points == 10 else (
                55 if num_points == 40 else 35
            ),
            marker="o",
            facecolors="white",
            edgecolors=[color],
            linewidths=1.7,
            zorder=3,
        )

        label = (
            f"{node}\n"
            f"{visit_labels[node]}"
        )

        ax.annotate(
            label,
            (x, y),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=(
                7.5 if num_points == 10
                else 5.8 if num_points == 40
                else 4.8
            ),
            zorder=5,
        )

    # UAV legend.
    legend_items = []

    for drone_id in sorted(routes, key=int):
        color = colors[int(drone_id) % len(colors)]

        legend_items.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=2,
                marker="o",
                markersize=5,
                label=f"UAV {int(drone_id) + 1}",
            )
        )

    ax.legend(
        handles=legend_items,
        loc="upper right",
        fontsize=7,
        framealpha=0.9,
        ncol=2 if num_points == 80 else 1,
    )

    ax.set_title(
        configuration_title,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xlabel("X coordinate (km)")
    ax.set_ylabel("Y coordinate (km)")

    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 10.5)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(
        True,
        linestyle="--",
        linewidth=0.5,
        alpha=0.35,
    )


def create_figure(num_points):
    instance = load_instance(num_points)
    coordinates = instance["coordinates"]

    if len(coordinates) != num_points + 1:
        raise ValueError(
            f"Expected {num_points + 1} coordinates, "
            f"found {len(coordinates)}."
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(
            19 if num_points < 80 else 22,
            7.5 if num_points < 80 else 9,
        ),
    )

    for ax, (configuration, title) in zip(
        axes,
        CONFIGURATIONS,
    ):
        solution = load_balanced_solution(
            num_points,
            configuration,
        )

        routes = json.loads(solution["routes"])

        validate_routes(
            routes,
            num_points,
        )

        plot_configuration(
            ax=ax,
            num_points=num_points,
            configuration=configuration,
            configuration_title=title,
            coordinates=coordinates,
            routes=routes,
        )

        print(
            f"n={num_points} | {configuration} | "
            f"Makespan={solution['makespan_min']:.3f} | "
            f"Weighted Arrival="
            f"{solution['weighted_arrival']:.3f}"
        )

    fig.suptitle(
        f"Directed UAV Route Graphs - "
        f"Balanced Solutions (n={num_points})",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Node label: demand-point ID | T: trip number, "
        "second number: visit order within that trip",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.045, 1, 0.94]
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"balanced_route_graphs_n{num_points}"
    )

    fig.savefig(
        output_path.with_suffix(".png"),
        dpi=350,
        bbox_inches="tight",
    )

    fig.savefig(
        output_path.with_suffix(".pdf"),
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}.png")
    print(f"Saved: {output_path}.pdf")


def main():
    for num_points in [10, 40, 80]:
        print(
            f"\n========== n={num_points} =========="
        )

        create_figure(num_points)

    print(
        "\nAll balanced route graphs generated successfully."
    )


if __name__ == "__main__":
    main()
