
from src.problem import Problem
from src.solution import Solution


def load_problem():
    return Problem.from_json(
        "data/instances/instance_small.json"
    )


def test_valid_solution():
    problem = load_problem()

    # Each point is served in an independent trip.
    routes = {
        0: [[1], [3], [5], [7], [9]],
        1: [[2], [4], [6], [8], [10]]
    }

    solution = Solution(routes)
    result = solution.validate(problem)

    assert result["is_valid"] is True
    assert result["violations"] == []


def test_duplicate_point_is_invalid():
    problem = load_problem()

    routes = {
        0: [[1], [2]],
        1: [[2], [3], [4], [5], [6], [7], [8], [9], [10]]
    }

    solution = Solution(routes)
    result = solution.validate(problem)

    assert result["is_valid"] is False
    assert any(
        "assigned more than once" in message
        for message in result["violations"]
    )


def test_missing_point_is_invalid():
    problem = load_problem()

    routes = {
        0: [[1], [2]],
        1: [[3], [4], [5], [6], [7], [8], [9]]
    }

    solution = Solution(routes)
    result = solution.validate(problem)

    assert result["is_valid"] is False
    assert any(
        "is not assigned" in message
        for message in result["violations"]
    )


def test_capacity_violation():
    problem = load_problem()

    # Points 3 and 6 have demands 8 and 10 in seed 42.
    routes = {
        0: [[3, 6]],
        1: [[1], [2], [4], [5], [7], [8], [9], [10]]
    }

    solution = Solution(routes)
    result = solution.validate(problem)

    assert result["is_valid"] is False
    assert any(
        "capacity exceeded" in message
        for message in result["violations"]
    )
