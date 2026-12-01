
from src.problem import Problem
from src.initial_solution import generate_initial_solution
from src.decoder import decode_solution


def main():
    problem = Problem.from_json(
        "data/instances/instance_small.json"
    )

    solution = generate_initial_solution(
        problem,
        seed=42
    )

    result = decode_solution(problem, solution)

    print("\n========== GENERATED SOLUTION ==========")

    for drone_id, trips in solution.routes.items():

        print(f"\nDrone {drone_id}:")

        for trip_number, trip in enumerate(trips, start=1):
            print(
                f"  Trip {trip_number}: "
                f"Depot -> {trip} -> Depot"
            )

    print("\n========== OBJECTIVE VALUES ==========")

    print(f"Makespan: {result['makespan']:.2f} minutes")

    print(
        "Weighted Arrival Time: "
        f"{result['weighted_arrival_time']:.2f}"
    )

    print(
        f"Total Energy: {result['total_energy_wh']:.2f} Wh"
    )

    print("\n========== VALIDATION ==========")

    validation = solution.validate(problem)

    print("Valid:", validation["is_valid"])


if __name__ == "__main__":
    main()
