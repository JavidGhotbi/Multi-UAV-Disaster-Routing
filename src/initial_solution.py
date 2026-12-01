
import random

from src.solution import Solution


def _calculate_trip_metrics(problem, trip):
    """
    Calculate the total energy and duration of a trip.

    The trip starts and ends at the depot.
    """

    route = [problem.depot] + list(trip) + [problem.depot]

    total_energy = 0.0
    total_duration = 0.0

    for index in range(len(route) - 1):
        origin = route[index]
        destination = route[index + 1]

        total_energy += problem.energies[origin, destination]
        total_duration += problem.times[origin, destination]

    # Add service time at every visited point.
    for point in trip:
        total_duration += problem.service_times[point - 1]

    return total_energy, total_duration


def _can_append_point(problem, trip, point):
    """
    Check whether a point can be appended to an existing trip.
    """

    candidate_trip = list(trip) + [point]

    total_demand = sum(
        problem.demands[p - 1] for p in candidate_trip
    )

    if total_demand > problem.capacity:
        return False

    total_energy, _ = _calculate_trip_metrics(
        problem, candidate_trip
    )

    if total_energy > problem.battery:
        return False

    return True


def _get_drone_workload(problem, trips):
    """
    Estimate the time required by a drone to complete
    its currently assigned trips.
    """

    if not trips:
        return 0.0

    workload = 0.0

    for index, trip in enumerate(trips):
        _, duration = _calculate_trip_metrics(problem, trip)
        workload += duration

        # Loading/recharging is needed between trips,
        # but not after the final trip.
        if index < len(trips) - 1:
            workload += problem.loading_time

    return workload


def generate_initial_solution(problem, seed=None):
    """
    Generate one feasible initial solution.

    Points are shuffled and assigned to the drone
    with the smallest estimated completion workload.

    A point is appended to the drone's latest trip
    whenever capacity and battery constraints allow it.
    Otherwise, a new trip is created.
    """

    rng = random.Random(seed)

    routes = {
        drone_id: []
        for drone_id in range(problem.num_drones)
    }

    points = list(range(1, problem.num_points + 1))
    rng.shuffle(points)

    for point in points:

        candidates = []

        for drone_id in range(problem.num_drones):

            drone_trips = routes[drone_id]

            if (
                drone_trips
                and _can_append_point(
                    problem, drone_trips[-1], point
                )
            ):
                # Option 1: append the point to the last trip.
                candidate_trip = drone_trips[-1] + [point]

                _, new_duration = _calculate_trip_metrics(
                    problem, candidate_trip
                )

                _, old_duration = _calculate_trip_metrics(
                    problem, drone_trips[-1]
                )

                current_workload = _get_drone_workload(
                    problem, drone_trips
                )

                projected_workload = (
                    current_workload
                    - old_duration
                    + new_duration
                )

                action = "append"

            else:
                # Option 2: create a new trip.
                _, new_duration = _calculate_trip_metrics(
                    problem, [point]
                )

                current_workload = _get_drone_workload(
                    problem, drone_trips
                )

                loading_delay = (
                    problem.loading_time
                    if drone_trips
                    else 0.0
                )

                projected_workload = (
                    current_workload
                    + loading_delay
                    + new_duration
                )

                action = "new_trip"

            # A small random value breaks equal-workload ties.
            tie_breaker = rng.random()

            candidates.append((
                projected_workload,
                tie_breaker,
                drone_id,
                action
            ))

        # Choose the drone with the smallest projected workload.
        _, _, selected_drone, selected_action = min(candidates)

        if selected_action == "append":
            routes[selected_drone][-1].append(point)
        else:
            routes[selected_drone].append([point])

    solution = Solution(routes)

    validation = solution.validate(problem)

    if not validation["is_valid"]:
        details = "\n".join(validation["violations"])
        raise RuntimeError(
            f"Initial solution generation failed:\n{details}"
        )

    return solution


def generate_initial_population(
    problem,
    population_size,
    seed=None
):
    """
    Generate a collection of feasible initial solutions.
    """

    if population_size < 1:
        raise ValueError("population_size must be at least 1.")

    rng = random.Random(seed)

    population = []

    for _ in range(population_size):
        solution_seed = rng.randint(0, 2**32 - 1)

        solution = generate_initial_solution(
            problem,
            seed=solution_seed
        )

        population.append(solution)

    return population
