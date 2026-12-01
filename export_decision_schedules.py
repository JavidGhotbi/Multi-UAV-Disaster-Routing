import argparse
import csv
import json
import math
from pathlib import Path

from src.problem import Problem
from src.solution import Solution
from src.decoder import decode_solution


INSTANCE_SIZES = (10, 40, 80)
CONFIGURATIONS = (
    "standard",
    "uniqueness_only",
    "full_diversity",
)
PREFERENCES = (
    "makespan_priority",
    "weighted_arrival_priority",
    "balanced",
)

BASE_DIR = Path("results") / "decision_analysis"


def load_decisions(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Decision file not found: {path}\n"
            "Run run_decision_analysis.py for this instance first."
        )

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    required = {
        "configuration",
        "preference",
        "seed",
        "solution_index",
        "makespan_min",
        "weighted_arrival",
        "total_energy_wh",
        "routes",
    }

    if not rows:
        raise ValueError(f"No decision rows found in {path}.")

    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(
            f"Missing columns in {path}: {sorted(missing)}"
        )

    return rows


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_int(value):
    return int(float(value))


def close_enough(a, b, rel_tol=1e-7, abs_tol=1e-6):
    return math.isclose(
        float(a), float(b),
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


def export_instance_schedule(num_points):
    instance_name = "small" if num_points == 10 else str(num_points)
    instance_path = (
        Path("data") / "instances" / f"instance_{instance_name}.json"
    )
    decision_path = BASE_DIR / f"n{num_points}" / "decision_solutions.csv"

    if not instance_path.exists():
        raise FileNotFoundError(f"Instance file not found: {instance_path}")

    problem = Problem.from_json(instance_path)
    decision_rows = load_decisions(decision_path)

    point_rows = []
    trip_rows = []
    drone_rows = []
    selection_rows = []

    expected_pairs = {
        (configuration, preference)
        for configuration in CONFIGURATIONS
        for preference in PREFERENCES
    }
    found_pairs = set()

    for row in decision_rows:
        configuration = row["configuration"]
        preference = row["preference"]

        if configuration not in CONFIGURATIONS:
            raise ValueError(f"Unexpected configuration: {configuration}")
        if preference not in PREFERENCES:
            raise ValueError(f"Unexpected preference: {preference}")

        pair = (configuration, preference)
        if pair in found_pairs:
            raise ValueError(
                f"Duplicate decision selection: {configuration}/{preference}"
            )
        found_pairs.add(pair)

        routes_data = json.loads(row["routes"])
        routes = {
            int(drone_id): [
                [int(point) for point in trip]
                for trip in trips
            ]
            for drone_id, trips in routes_data.items()
        }
        solution = Solution(routes)

        validation = solution.validate(problem)
        if not validation["is_valid"]:
            raise ValueError(
                f"Invalid selected solution {configuration}/{preference}: "
                + "; ".join(validation["violations"])
            )

        schedule = decode_solution(problem, solution)

        stored_makespan = float(row["makespan_min"])
        stored_weighted = float(row["weighted_arrival"])
        stored_energy = float(row["total_energy_wh"])

        makespan_match = close_enough(
            schedule["makespan"], stored_makespan
        )
        weighted_match = close_enough(
            schedule["weighted_arrival_time"], stored_weighted
        )
        energy_match = close_enough(
            schedule["total_energy_wh"], stored_energy
        )

        all_metrics_match = (
            makespan_match and weighted_match and energy_match
        )

        selection_id = (
            f"{configuration}_{preference}"
        )
        seed = as_int(row["seed"])
        solution_index = as_int(row["solution_index"])

        # Point-level schedule
        point_to_route = {}
        for drone_id, trips in routes.items():
            for trip_number, trip in enumerate(trips, start=1):
                for visit_order, point in enumerate(trip, start=1):
                    point_to_route[point] = (
                        drone_id, trip_number, visit_order
                    )

        for point in range(1, problem.num_points + 1):
            drone_id, trip_number, visit_order = point_to_route[point]
            point_rows.append({
                "selection_id": selection_id,
                "configuration": configuration,
                "preference": preference,
                "seed": seed,
                "solution_index": solution_index,
                "point_id": point,
                "drone_id": drone_id,
                "trip_number": trip_number,
                "visit_order": visit_order,
                "demand_kg": float(problem.demands[point - 1]),
                "priority": float(problem.priorities[point - 1]),
                "arrival_time_min": float(
                    schedule["arrival_times"][point]
                ),
                "service_start_time_min": float(
                    schedule["service_start_times"][point]
                ),
                "service_end_time_min": float(
                    schedule["service_end_times"][point]
                ),
                "service_duration_min": float(
                    problem.service_times[point - 1]
                ),
            })

        # Trip-level schedule and per-drone summary
        for drone_id in range(problem.num_drones):
            drone_trips = routes.get(drone_id, [])
            decoded_trips = schedule["trip_details"].get(drone_id, [])

            drone_energy = 0.0
            drone_flight_and_service_time = 0.0
            recharge_loading_time = 0.0
            drone_point_count = 0

            for trip_number, (trip, detail) in enumerate(
                zip(drone_trips, decoded_trips), start=1
            ):
                trip_energy = float(detail["energy_wh"])
                drone_energy += trip_energy
                drone_flight_and_service_time += float(detail["duration"])
                recharge_loading_time += (
                    float(problem.loading_time)
                    if trip_number < len(drone_trips) else 0.0
                )
                drone_point_count += len(trip)

                next_trip_start = (
                    float(detail["completion_time"]) + float(problem.loading_time)
                    if trip_number < len(drone_trips)
                    else None
                )

                trip_rows.append({
                    "selection_id": selection_id,
                    "configuration": configuration,
                    "preference": preference,
                    "seed": seed,
                    "solution_index": solution_index,
                    "drone_id": drone_id,
                    "trip_number": trip_number,
                    "point_sequence": json.dumps(trip, ensure_ascii=False),
                    "number_of_points": len(trip),
                    "trip_start_time_min": float(detail["start_time"]),
                    "trip_completion_time_min": float(
                        detail["completion_time"]
                    ),
                    "trip_duration_min": float(detail["duration"]),
                    "trip_energy_wh": trip_energy,
                    "loading_recharging_duration_min": (
                        float(problem.loading_time)
                        if trip_number < len(drone_trips) else 0.0
                    ),
                    "next_trip_start_time_min": next_trip_start,
                })

            drone_completion = float(
                schedule["drone_completion_times"].get(drone_id, 0.0)
            )

            drone_rows.append({
                "selection_id": selection_id,
                "configuration": configuration,
                "preference": preference,
                "seed": seed,
                "solution_index": solution_index,
                "drone_id": drone_id,
                "number_of_trips": len(drone_trips),
                "number_of_served_points": drone_point_count,
                "completion_time_min": drone_completion,
                "sum_trip_durations_min": drone_flight_and_service_time,
                "total_loading_recharging_time_min": recharge_loading_time,
                "total_energy_wh": drone_energy,
            })

        selection_rows.append({
            "selection_id": selection_id,
            "configuration": configuration,
            "preference": preference,
            "seed": seed,
            "solution_index": solution_index,
            "stored_makespan_min": stored_makespan,
            "recomputed_makespan_min": float(schedule["makespan"]),
            "makespan_matches": makespan_match,
            "stored_weighted_arrival": stored_weighted,
            "recomputed_weighted_arrival": float(
                schedule["weighted_arrival_time"]
            ),
            "weighted_arrival_matches": weighted_match,
            "stored_total_energy_wh": stored_energy,
            "recomputed_total_energy_wh": float(
                schedule["total_energy_wh"]
            ),
            "energy_matches": energy_match,
            "route_validation_passed": validation["is_valid"],
            "all_checks_passed": all_metrics_match and validation["is_valid"],
        })

    missing_pairs = expected_pairs - found_pairs
    if missing_pairs:
        missing_text = ", ".join(
            f"{configuration}/{preference}"
            for configuration, preference in sorted(missing_pairs)
        )
        raise ValueError(
            f"Missing decision selections for n={num_points}: {missing_text}"
        )

    output_dir = BASE_DIR / f"n{num_points}"
    write_csv(
        output_dir / "point_schedule.csv",
        point_rows,
        [
            "selection_id", "configuration", "preference", "seed",
            "solution_index", "point_id", "drone_id", "trip_number",
            "visit_order", "demand_kg", "priority", "arrival_time_min",
            "service_start_time_min", "service_end_time_min",
            "service_duration_min",
        ],
    )
    write_csv(
        output_dir / "trip_schedule.csv",
        trip_rows,
        [
            "selection_id", "configuration", "preference", "seed",
            "solution_index", "drone_id", "trip_number", "point_sequence",
            "number_of_points", "trip_start_time_min",
            "trip_completion_time_min", "trip_duration_min",
            "trip_energy_wh", "loading_recharging_duration_min",
            "next_trip_start_time_min",
        ],
    )
    write_csv(
        output_dir / "drone_summary.csv",
        drone_rows,
        [
            "selection_id", "configuration", "preference", "seed",
            "solution_index", "drone_id", "number_of_trips",
            "number_of_served_points", "completion_time_min",
            "sum_trip_durations_min",
            "total_loading_recharging_time_min", "total_energy_wh",
        ],
    )
    write_csv(
        output_dir / "schedule_validation.csv",
        selection_rows,
        [
            "selection_id", "configuration", "preference", "seed",
            "solution_index", "stored_makespan_min",
            "recomputed_makespan_min", "makespan_matches",
            "stored_weighted_arrival", "recomputed_weighted_arrival",
            "weighted_arrival_matches", "stored_total_energy_wh",
            "recomputed_total_energy_wh", "energy_matches",
            "route_validation_passed", "all_checks_passed",
        ],
    )

    passed = sum(
        1 for item in selection_rows if item["all_checks_passed"]
    )
    print(
        f"n={num_points}: exported {len(selection_rows)} selected schedules; "
        f"{passed}/{len(selection_rows)} passed validation."
    )
    print(f"Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Export point-, trip-, and drone-level schedules for all "
            "27 decision-maker selected solutions."
        )
    )
    parser.add_argument(
        "--n",
        type=int,
        choices=INSTANCE_SIZES,
        default=None,
        help="Instance size to export. Omit to export all sizes.",
    )
    args = parser.parse_args()

    sizes = [args.n] if args.n is not None else list(INSTANCE_SIZES)
    for num_points in sizes:
        export_instance_schedule(num_points)


if __name__ == "__main__":
    main()
