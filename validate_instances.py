
from src.problem import Problem
from src.solution import Solution


INSTANCE_FILES = [
    ("data/instances/instance_40.json", 40, 5),
    ("data/instances/instance_80.json", 80, 8),
]


def main():
    for file_path, expected_points, expected_drones in INSTANCE_FILES:
        print(f"\n{'=' * 55}")
        print(f"Checking: {file_path}")
        print("=" * 55)

        problem = Problem.from_json(file_path)

        print("Points:", problem.num_points)
        print("Drones:", problem.num_drones)
        print("Capacity:", problem.capacity)
        print("Battery:", problem.battery)

        assert problem.num_points == expected_points
        assert problem.num_drones == expected_drones

        assert problem.coordinates.shape == (expected_points + 1, 2)
        assert problem.demands.shape == (expected_points,)
        assert problem.priorities.shape == (expected_points,)
        assert problem.distances.shape == (
            expected_points + 1,
            expected_points + 1,
        )
        assert problem.times.shape == problem.distances.shape
        assert problem.energies.shape == problem.distances.shape

        # Assign each point as an independent round trip.
        routes = {
            drone_id: []
            for drone_id in range(problem.num_drones)
        }

        for point in range(1, problem.num_points + 1):
            drone_id = (point - 1) % problem.num_drones
            routes[drone_id].append([point])

        solution = Solution(routes)
        result = solution.validate(problem)

        print("Validation:", result["is_valid"])

        if result["violations"]:
            for violation in result["violations"]:
                print("ERROR:", violation)

        assert result["is_valid"], "Instance validation failed!"

        print("All checks passed.")

    print("\nBoth instances validated successfully.")


if __name__ == "__main__":
    main()
