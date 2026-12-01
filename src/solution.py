
class Solution:
    """
    Represents a multi-drone, multi-trip routing solution.

    Example:
    {
        0: [[1, 4, 3], [2, 5]],
        1: [[6, 7], [8, 9, 10]]
    }
    """

    def __init__(self, routes):
        self.routes = routes

    def get_all_visited_points(self):
        """Return all visited points across all drones and trips."""

        points = []

        for drone_trips in self.routes.values():
            for trip in drone_trips:
                points.extend(trip)

        return points

    def validate(self, problem):
        """
        Check assignment, capacity and battery constraints.

        Returns a dictionary containing validity and violations.
        """

        violations = []

        # Check drone identifiers.
        expected_drones = set(range(problem.num_drones))
        actual_drones = set(self.routes.keys())

        if actual_drones != expected_drones:
            violations.append("Invalid drone identifiers.")

        # Check that every point is visited exactly once.
        visited = self.get_all_visited_points()

        for point in visited:
            if not isinstance(point, int):
                violations.append(
                    f"Point identifier {point} is not an integer."
                )

        invalid_points = [
            p for p in visited
            if not isinstance(p, int)
            or p < 1
            or p > problem.num_points
        ]

        if invalid_points:
            violations.append(
                f"Invalid point identifiers: {invalid_points}"
            )

        valid_visited = [
            p for p in visited
            if isinstance(p, int)
            and 1 <= p <= problem.num_points
        ]

        for point in range(1, problem.num_points + 1):
            count = valid_visited.count(point)

            if count == 0:
                violations.append(
                    f"Point {point} is not assigned."
                )
            elif count > 1:
                violations.append(
                    f"Point {point} is assigned more than once."
                )

        # Check each trip.
        for drone_id, trips in self.routes.items():

            for trip_index, trip in enumerate(trips, start=1):

                if not trip:
                    violations.append(
                        f"Drone {drone_id}, trip {trip_index} is empty."
                    )
                    continue

                # Capacity constraint.
                if all(
                    isinstance(p, int)
                    and 1 <= p <= problem.num_points
                    for p in trip
                ):
                    total_demand = sum(
                        problem.demands[p - 1] for p in trip
                    )

                    if total_demand > problem.capacity:
                        violations.append(
                            f"Drone {drone_id}, trip {trip_index}: "
                            f"capacity exceeded "
                            f"({total_demand} > {problem.capacity})."
                        )

                    # Energy constraint:
                    # Depot -> points -> Depot
                    route = [0] + trip + [0]

                    total_energy = sum(
                        problem.energies[route[i], route[i + 1]]
                        for i in range(len(route) - 1)
                    )

                    if total_energy > problem.battery:
                        violations.append(
                            f"Drone {drone_id}, trip {trip_index}: "
                            f"battery exceeded "
                            f"({total_energy:.2f} > "
                            f"{problem.battery:.2f} Wh)."
                        )

        return {
            "is_valid": len(violations) == 0,
            "violations": violations,
        }

    def __repr__(self):
        return f"Solution(routes={self.routes})"
