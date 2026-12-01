
import pytest

from src.problem import Problem
from src.solution import Solution
from src.decoder import decode_solution


def create_test_problem():
    """
    Creates a small deterministic problem
    with three points and two drones.
    """

    data = {
        "parameters": {
            "num_points": 3,
            "num_drones": 2,
            "capacity_kg": 10,
            "speed_kmh": 60,
            "battery_wh": 1000,
            "loading_time_min": 5,
            "average_power_w": 500,
        },

        "coordinates": [
            [0, 0],
            [1, 0],
            [2, 0],
            [3, 0],
        ],

        "demands": [2, 3, 4],
        "priorities": [1, 3, 5],
        "service_times": [2, 2, 2],

        "distance_matrix": [
            [0, 1, 2, 3],
            [1, 0, 1, 2],
            [2, 1, 0, 1],
            [3, 2, 1, 0],
        ],

        "time_matrix": [
            [0, 1, 2, 3],
            [1, 0, 1, 2],
            [2, 1, 0, 1],
            [3, 2, 1, 0],
        ],

        "energy_matrix": [
            [0, 10, 20, 30],
            [10, 0, 10, 20],
            [20, 10, 0, 10],
            [30, 20, 10, 0],
        ],
    }

    return Problem(data)


def test_single_trip_timing():
    problem = create_test_problem()

    solution = Solution({
        0: [[1, 2]],
        1: [[3]],
    })

    result = decode_solution(problem, solution)

    # Drone 0:
    # Depot -> 1 -> 2 -> Depot
    #
    # Arrival at point 1 = 1
    # Service at point 1 = 2
    # Arrival at point 2 = 1 + 2 + 1 = 4
    # Service at point 2 = 2
    # Return to depot = 2
    # Completion = 8

    assert result["arrival_times"][1] == pytest.approx(1)
    assert result["arrival_times"][2] == pytest.approx(4)

    assert (
        result["trip_details"][0][0]["completion_time"]
        == pytest.approx(8)
    )


def test_multiple_trips_loading_time():
    problem = create_test_problem()

    solution = Solution({
        0: [[1], [2]],
        1: [[3]],
    })

    result = decode_solution(problem, solution)

    # Drone 0, first trip:
    # Depot -> 1 -> Depot
    # 1 + 2 + 1 = 4 minutes

    first_trip_end = 4

    # Second trip starts after 5 minutes of loading/recharging.
    second_trip_start = first_trip_end + 5

    assert (
        result["trip_details"][0][1]["start_time"]
        == pytest.approx(second_trip_start)
    )

    # Arrival at point 2 = 9 + 2
    assert result["arrival_times"][2] == pytest.approx(11)


def test_objective_values():
    problem = create_test_problem()

    solution = Solution({
        0: [[1, 2]],
        1: [[3]],
    })

    result = decode_solution(problem, solution)

    # Drone 0 completion = 8
    # Drone 1:
    # Depot -> 3 -> Depot
    # 3 + 2 + 3 = 8
    #
    # Makespan = 8

    assert result["makespan"] == pytest.approx(8)

    # Weighted arrival time:
    # Point 1: priority 1 * arrival 1 = 1
    # Point 2: priority 3 * arrival 4 = 12
    # Point 3: priority 5 * arrival 3 = 15
    #
    # Total = 28

    assert (
        result["weighted_arrival_time"]
        == pytest.approx(28)
    )


def test_total_energy():
    problem = create_test_problem()

    solution = Solution({
        0: [[1, 2]],
        1: [[3]],
    })

    result = decode_solution(problem, solution)

    # Drone 0:
    # Depot -> 1 -> 2 -> Depot
    # 10 + 10 + 20 = 40 Wh
    #
    # Drone 1:
    # Depot -> 3 -> Depot
    # 30 + 30 = 60 Wh
    #
    # Total = 100 Wh

    assert result["total_energy_wh"] == pytest.approx(100)


def test_invalid_solution_raises_error():
    problem = create_test_problem()

    solution = Solution({
        0: [[1]],
        1: [[2]],
    })

    with pytest.raises(ValueError):
        decode_solution(problem, solution)
