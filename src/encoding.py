import math
import random

from src.solution import Solution
from src.initial_solution import (
    _calculate_trip_metrics,
    _can_append_point,
    _get_drone_workload,
)


def validate_chromosome(problem, chromosome):
    """Check whether a chromosome is a valid permutation."""

    if not isinstance(chromosome, (list, tuple)):
        return False

    if len(chromosome) != problem.num_points:
        return False

    if any(
        not isinstance(point, int) or isinstance(point, bool)
        for point in chromosome
    ):
        return False

    return sorted(chromosome) == list(
        range(1, problem.num_points + 1)
    )


def create_random_chromosome(problem, seed=None):
    """Create a random permutation of all service points."""

    rng = random.Random(seed)

    chromosome = list(range(1, problem.num_points + 1))
    rng.shuffle(chromosome)

    return chromosome


def chromosome_to_solution(problem, chromosome):
    """
    Convert a permutation chromosome into a feasible
    multi-drone, multi-trip solution.

    The chromosome determines point processing order.
    Drone assignment and trip boundaries are determined
    by a deterministic workload-balancing heuristic.
    """

    if not validate_chromosome(problem, chromosome):
        raise ValueError("Invalid chromosome.")

    routes = {
        drone_id: []
        for drone_id in range(problem.num_drones)
    }

    for point in chromosome:

        candidates = []

        for drone_id in range(problem.num_drones):

            trips = routes[drone_id]

            current_workload = _get_drone_workload(
                problem, trips
            )

            if trips and _can_append_point(
                problem, trips[-1], point
            ):
                old_duration = _calculate_trip_metrics(
                    problem, trips[-1]
                )[1]

                candidate_trip = trips[-1] + [point]

                new_duration = _calculate_trip_metrics(
                    problem, candidate_trip
                )[1]

                projected_workload = (
                    current_workload
                    - old_duration
                    + new_duration
                )

                action = "append"

            else:
                new_duration = _calculate_trip_metrics(
                    problem, [point]
                )[1]

                loading_delay = (
                    problem.loading_time if trips else 0.0
                )

                projected_workload = (
                    current_workload
                    + loading_delay
                    + new_duration
                )

                action = "new_trip"

            candidates.append((
                projected_workload,
                drone_id,
                action
            ))

        _, selected_drone, action = min(candidates)

        if action == "append":
            routes[selected_drone][-1].append(point)
        else:
            routes[selected_drone].append([point])

    solution = Solution(routes)

    validation = solution.validate(problem)

    if not validation["is_valid"]:
        raise RuntimeError(
            "Chromosome decoding produced an invalid solution: "
            + "; ".join(validation["violations"])
        )

    return solution


def chromosome_to_solution_randomized(
    problem,
    chromosome,
    seed=None,
    alpha=1.0,
):
    """
    Convert a permutation chromosome into a feasible
    multi-drone, multi-trip solution using randomized
    workload-aware drone assignment.

    alpha controls the selection bias:
    - alpha = 0: uniform random selection.
    - alpha = 1: stronger preference for lower workload.

    A point is appended to the latest trip whenever
    capacity and battery constraints allow it.
    Otherwise, a new single-point trip is created.
    """

    if not validate_chromosome(problem, chromosome):
        raise ValueError("Invalid chromosome.")

    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not 0.0 <= alpha <= 1.0
    ):
        raise ValueError("alpha must be between 0 and 1.")

    rng = random.Random(seed)

    routes = {
        drone_id: []
        for drone_id in range(problem.num_drones)
    }

    for point in chromosome:

        # Every point must be feasible as an independent trip.
        single_trip_energy, _ = _calculate_trip_metrics(
            problem, [point]
        )

        if (
            problem.demands[point - 1] > problem.capacity
            or single_trip_energy > problem.battery
        ):
            raise ValueError(
                f"Point {point} cannot be served as an "
                "independent trip."
            )

        candidates = []

        for drone_id in range(problem.num_drones):

            trips = routes[drone_id]

            current_workload = _get_drone_workload(
                problem, trips
            )

            if trips and _can_append_point(
                problem, trips[-1], point
            ):
                old_duration = _calculate_trip_metrics(
                    problem, trips[-1]
                )[1]

                candidate_trip = trips[-1] + [point]

                new_duration = _calculate_trip_metrics(
                    problem, candidate_trip
                )[1]

                projected_workload = (
                    current_workload
                    - old_duration
                    + new_duration
                )

                action = "append"

            else:
                new_duration = _calculate_trip_metrics(
                    problem, [point]
                )[1]

                loading_delay = (
                    problem.loading_time if trips else 0.0
                )

                projected_workload = (
                    current_workload
                    + loading_delay
                    + new_duration
                )

                action = "new_trip"

            candidates.append((
                projected_workload,
                drone_id,
                action,
            ))

        # Normalize projected workloads before calculating weights.
        workloads = [
            candidate[0] for candidate in candidates
        ]

        min_workload = min(workloads)
        max_workload = max(workloads)
        workload_range = max_workload - min_workload

        if workload_range == 0:
            weights = [1.0] * len(candidates)
        else:
            weights = [
                math.exp(
                    -alpha
                    * (workload - min_workload)
                    / workload_range
                )
                for workload in workloads
            ]

        # Randomized weighted selection.
        selected_candidate = rng.choices(
            candidates,
            weights=weights,
            k=1,
        )[0]

        _, selected_drone, action = selected_candidate

        if action == "append":
            routes[selected_drone][-1].append(point)
        else:
            routes[selected_drone].append([point])

    solution = Solution(routes)

    validation = solution.validate(problem)

    if not validation["is_valid"]:
        raise RuntimeError(
            "Randomized chromosome decoding produced "
            "an invalid solution: "
            + "; ".join(validation["violations"])
        )

    return solution



def solution_to_chromosome(solution):
    """
    Convert a solution into a permutation.

    Trip boundaries and drone assignments are not retained.
    """

    chromosome = []

    for drone_id in sorted(solution.routes):
        for trip in solution.routes[drone_id]:
            chromosome.extend(trip)

    return chromosome


def create_initial_population_chromosomes(
    problem,
    population_size,
    seed=None,
):
    """
    Generate a diverse initial population using:
    1. Random permutation.
    2. Priority-biased weighted sampling.
    3. Distance-biased weighted sampling.
    """

    if (
        not isinstance(population_size, int)
        or isinstance(population_size, bool)
        or population_size < 1
    ):
        raise ValueError(
            "population_size must be a positive integer."
        )

    rng = random.Random(seed)

    points = list(range(1, problem.num_points + 1))

    def weighted_random_order(weights):
        remaining = points.copy()
        result = []

        while remaining:
            remaining_weights = [
                weights[point - 1]
                for point in remaining
            ]

            total_weight = sum(remaining_weights)
            threshold = rng.random() * total_weight
            cumulative = 0.0

            selected_index = len(remaining) - 1

            for index, weight in enumerate(remaining_weights):
                cumulative += weight

                if cumulative >= threshold:
                    selected_index = index
                    break

            result.append(remaining.pop(selected_index))

        return result

    population = []

    for index in range(population_size):
        strategy = index % 3

        if strategy == 0:
            chromosome = points.copy()
            rng.shuffle(chromosome)

        elif strategy == 1:
            weights = [
                float(priority)
                for priority in problem.priorities
            ]

            chromosome = weighted_random_order(weights)

        else:
            weights = [
                1.0 / max(
                    float(problem.distances[problem.depot, point]),
                    1e-9,
                )
                for point in points
            ]

            chromosome = weighted_random_order(weights)

        population.append(chromosome)

    return population
