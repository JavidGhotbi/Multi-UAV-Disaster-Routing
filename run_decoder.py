
from src.problem import Problem
from src.solution import Solution
from src.decoder import decode_solution


def main():
    problem = Problem.from_json(
        "data/instances/instance_small.json"
    )

    # A feasible initial solution.
    routes = {
        0: [[1], [3], [5], [7], [9]],
        1: [[2], [4], [6], [8], [10]]
    }

    solution = Solution(routes)

    result = decode_solution(problem, solution)

    print("\n========== OBJECTIVE VALUES ==========")

    print(
        f"Makespan: "
        f"{result['makespan']:.2f} minutes"
    )

    print(
        f"Weighted Arrival Time: "
        f"{result['weighted_arrival_time']:.2f}"
    )

    print(
        f"Total Energy: "
        f"{result['total_energy_wh']:.2f} Wh"
    )

    print("\n========== ARRIVAL TIMES ==========")

    for point in sorted(result["arrival_times"]):
        print(
            f"Point {point}: "
            f"{result['arrival_times'][point]:.2f} minutes"
        )

    print("\n========== DRONE SCHEDULES ==========")

    for drone_id, trips in result["trip_details"].items():

        print(f"\nDrone {drone_id}:")

        for trip in trips:
            print(
                f"  Trip {trip['trip_number']}: "
                f"{trip['points']}"
            )

            print(
                f"    Start: "
                f"{trip['start_time']:.2f} min"
            )

            print(
                f"    Completion: "
                f"{trip['completion_time']:.2f} min"
            )

            print(
                f"    Duration: "
                f"{trip['duration']:.2f} min"
            )

            print(
                f"    Energy: "
                f"{trip['energy_wh']:.2f} Wh"
            )


if __name__ == "__main__":
    main()
