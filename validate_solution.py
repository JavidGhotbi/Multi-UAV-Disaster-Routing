
from src.problem import Problem
from src.solution import Solution


def main():
    problem = Problem.from_json(
        "data/instances/instance_small.json"
    )

    routes = {
        0: [[1], [3], [5], [7], [9]],
        1: [[2], [4], [6], [8], [10]]
    }

    solution = Solution(routes)
    result = solution.validate(problem)

    print("\n--- Problem Summary ---")
    print(problem.summary())

    print("\n--- Proposed Solution ---")
    for drone_id, trips in solution.routes.items():
        print(f"\nDrone {drone_id}:")

        for trip_number, trip in enumerate(trips, start=1):
            print(f"  Trip {trip_number}: Depot -> {trip} -> Depot")

    print("\n--- Validation Result ---")
    print("Valid:", result["is_valid"])

    if result["violations"]:
        for violation in result["violations"]:
            print("-", violation)
    else:
        print("No constraint violations found.")


if __name__ == "__main__":
    main()
