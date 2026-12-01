
from src.problem import Problem
from src.initial_solution import (
    generate_initial_solution,
    generate_initial_population,
)


def load_problem():
    return Problem.from_json(
        "data/instances/instance_small.json"
    )


def test_generated_solution_is_valid():
    problem = load_problem()

    solution = generate_initial_solution(problem, seed=42)

    result = solution.validate(problem)

    assert result["is_valid"] is True


def test_all_points_are_assigned_exactly_once():
    problem = load_problem()

    solution = generate_initial_solution(problem, seed=10)

    visited = solution.get_all_visited_points()

    assert sorted(visited) == list(
        range(1, problem.num_points + 1)
    )


def test_generated_trips_respect_constraints():
    problem = load_problem()

    solution = generate_initial_solution(problem, seed=20)

    result = solution.validate(problem)

    assert result["is_valid"] is True

    for drone_trips in solution.routes.values():
        for trip in drone_trips:

            total_demand = sum(
                problem.demands[point - 1]
                for point in trip
            )

            assert total_demand <= problem.capacity


def test_generation_is_reproducible():
    problem = load_problem()

    solution_a = generate_initial_solution(
        problem, seed=123
    )

    solution_b = generate_initial_solution(
        problem, seed=123
    )

    assert solution_a.routes == solution_b.routes


def test_multiple_points_can_be_serviced_in_one_trip():
    problem = load_problem()

    # Use one drone and generous limits to make
    # a single trip containing all points feasible.
    problem.num_drones = 1
    problem.capacity = 100
    problem.battery = 10000

    solution = generate_initial_solution(
        problem, seed=42
    )

    assert len(solution.routes[0]) == 1
    assert len(solution.routes[0][0]) == problem.num_points


def test_initial_population_size():
    problem = load_problem()

    population = generate_initial_population(
        problem,
        population_size=8,
        seed=42
    )

    assert len(population) == 8

    for solution in population:
        assert solution.validate(problem)["is_valid"]
