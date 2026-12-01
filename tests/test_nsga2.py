import math
import pytest

from src.problem import Problem
from src.algorithms.nsga2 import (
    evaluate_chromosome,
    run_nsga2,
)

from src.algorithms.nsga2 import (
    dominates,
    fast_non_dominated_sort,
    calculate_crowding_distance,
    assign_front_ranks,
    binary_tournament_selection,
    environmental_selection,
)


def test_dominates():
    assert dominates((10, 20), (12, 25))


def test_does_not_dominate_when_objectives_conflict():
    assert not dominates((10, 30), (12, 25))


def test_equal_objectives_do_not_dominate():
    assert not dominates((10, 20), (10, 20))


def test_dominance_is_not_symmetric():
    a = (10, 20)
    b = (12, 25)

    assert dominates(a, b)
    assert not dominates(b, a)


def test_dominance_rejects_different_dimensions():
    with pytest.raises(ValueError):
        dominates((10, 20), (12,))


def test_non_dominated_sort():
    objectives = [
        (10, 10),  # Front 0
        (12, 12),  # Front 1
        (8, 15),   # Front 0
        (15, 8),   # Front 0
        (16, 16),  # Front 2
    ]

    fronts = fast_non_dominated_sort(objectives)

    assert set(fronts[0]) == {0, 2, 3}
    assert set(fronts[1]) == {1}
    assert set(fronts[2]) == {4}


def test_all_solutions_are_non_dominated():
    objectives = [
        (10, 30),
        (20, 20),
        (30, 10),
    ]

    fronts = fast_non_dominated_sort(objectives)

    assert len(fronts) == 1
    assert set(fronts[0]) == {0, 1, 2}


def test_empty_population():
    assert fast_non_dominated_sort([]) == []


def test_crowding_distance_boundaries():
    objectives = [
        (1, 5),
        (2, 4),
        (3, 3),
        (4, 2),
        (5, 1),
    ]

    front = [0, 1, 2, 3, 4]

    distances = calculate_crowding_distance(
        objectives, front
    )

    assert math.isinf(distances[0])
    assert math.isinf(distances[4])


def test_crowding_distance_middle_solutions():
    objectives = [
        (1, 5),
        (2, 4),
        (3, 3),
        (4, 2),
        (5, 1),
    ]

    front = [0, 1, 2, 3, 4]

    distances = calculate_crowding_distance(
        objectives, front
    )

    assert distances[1] == pytest.approx(1.0)
    assert distances[2] == pytest.approx(1.0)
    assert distances[3] == pytest.approx(1.0)


def test_crowding_distance_with_two_solutions():
    objectives = [
        (10, 20),
        (15, 10),
    ]

    distances = calculate_crowding_distance(
        objectives, [0, 1]
    )

    assert math.isinf(distances[0])
    assert math.isinf(distances[1])


def test_crowding_distance_constant_objective():
    objectives = [
        (1, 5),
        (2, 5),
        (3, 5),
        (4, 5),
    ]

    distances = calculate_crowding_distance(
        objectives, [0, 1, 2, 3]
    )

    assert math.isinf(distances[0])
    assert math.isinf(distances[3])
    assert distances[1] == pytest.approx(2 / 3)
    assert distances[2] == pytest.approx(2 / 3)


import random


def test_assign_front_ranks():
    fronts = [
        [0, 2, 3],
        [1],
        [4],
    ]

    ranks = assign_front_ranks(fronts, 5)

    assert ranks == [0, 1, 0, 0, 2]


def test_assign_front_ranks_rejects_missing_solution():
    with pytest.raises(ValueError):
        assign_front_ranks([[0, 1]], 3)


def test_assign_front_ranks_rejects_duplicate_solution():
    with pytest.raises(ValueError):
        assign_front_ranks([[0, 1], [1, 2]], 3)


def test_binary_tournament_prefers_better_rank():
    ranks = [0, 1]
    distances = [1.0, 100.0]

    rng = random.Random(42)

    winner = binary_tournament_selection(
        ranks, distances, rng
    )

    assert winner == 0


def test_binary_tournament_prefers_higher_crowding_distance():
    ranks = [0, 0]
    distances = [0.5, 2.0]

    rng = random.Random(42)

    winner = binary_tournament_selection(
        ranks, distances, rng
    )

    assert winner == 1


def test_binary_tournament_accepts_infinite_crowding_distance():
    ranks = [0, 0]
    distances = [float("inf"), 1.0]

    rng = random.Random(42)

    winner = binary_tournament_selection(
        ranks, distances, rng
    )

    assert winner == 0


def test_binary_tournament_rejects_single_solution():
    with pytest.raises(ValueError):
        binary_tournament_selection([0], [1.0])


def test_environmental_selection_keeps_first_front():
    objectives = [
        (10, 10),
        (8, 15),
        (15, 8),
        (16, 16),
    ]

    selected = environmental_selection(
        objectives, population_size=3
    )

    assert set(selected) == {0, 1, 2}


def test_environmental_selection_uses_crowding_distance():
    objectives = [
        (1, 5),
        (2, 4),
        (3, 3),
        (4, 2),
        (5, 1),
    ]

    selected = environmental_selection(
        objectives, population_size=3
    )

    # The two extreme solutions must be preserved.
    assert 0 in selected
    assert 4 in selected

    # Exactly three solutions must be selected.
    assert len(selected) == 3


def test_environmental_selection_rejects_invalid_size():
    objectives = [
        (10, 10),
        (20, 20),
    ]

    with pytest.raises(ValueError):
        environmental_selection(objectives, 3)

    with pytest.raises(ValueError):
        environmental_selection(objectives, 0)


def load_test_problem():
    return Problem.from_json(
        "data/instances/instance_small.json"
    )


def test_evaluate_chromosome():
    problem = load_test_problem()

    chromosome = list(range(1, problem.num_points + 1))

    individual = evaluate_chromosome(
        problem,
        chromosome,
    )

    assert individual["chromosome"] == chromosome
    assert len(individual["objectives"]) == 2

    assert individual["objectives"][0] > 0
    assert individual["objectives"][1] > 0

    assert individual["total_energy_wh"] > 0
    assert individual["solution"].validate(problem)["is_valid"]


def test_run_nsga2_basic_execution():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=42,
    )

    assert len(result["population"]) == 8
    assert len(result["history"]) == 5

    assert len(result["pareto_front"]) >= 1

    for individual in result["population"]:
        assert individual["solution"].validate(
            problem
        )["is_valid"]

        assert len(individual["chromosome"]) == problem.num_points
        assert len(individual["objectives"]) == 2


def test_run_nsga2_reproducibility():
    problem = load_test_problem()

    first = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=123,
    )

    second = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=123,
    )

    first_chromosomes = [
        individual["chromosome"]
        for individual in first["population"]
    ]

    second_chromosomes = [
        individual["chromosome"]
        for individual in second["population"]
    ]

    assert first_chromosomes == second_chromosomes

    assert first["history"] == second["history"]


def test_run_nsga2_zero_generations():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=6,
        generations=0,
        seed=42,
    )

    assert len(result["population"]) == 6
    assert len(result["pareto_front"]) >= 1
    assert result["history"] == []


def test_final_pareto_front_is_non_dominated():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=12,
        generations=10,
        seed=42,
    )

    pareto_front = result["pareto_front"]

    for i, individual_a in enumerate(pareto_front):
        for j, individual_b in enumerate(pareto_front):

            if i == j:
                continue

            assert not dominates(
                individual_a["objectives"],
                individual_b["objectives"],
            )


def test_crowding_distance_all_objectives_constant():
    objectives = [
        (5, 10),
        (5, 10),
        (5, 10),
        (5, 10),
    ]

    distances = calculate_crowding_distance(
        objectives,
        [0, 1, 2, 3],
    )

    assert distances == {
        0: 0.0,
        1: 0.0,
        2: 0.0,
        3: 0.0,
    }


def test_crowding_distance_equal_boundary_values():
    objectives = [
        (1, 5),
        (1, 4),
        (2, 3),
        (4, 2),
        (5, 1),
        (5, 0),
    ]

    front = [0, 1, 2, 3, 4, 5]

    distances = calculate_crowding_distance(
        objectives,
        front,
    )

    # Both solutions at the minimum of objective 1
    # and both solutions at its maximum are boundaries.
    assert math.isinf(distances[0])
    assert math.isinf(distances[1])
    assert math.isinf(distances[4])
    assert math.isinf(distances[5])


def test_crowding_distance_equal_interior_values():
    objectives = [
        (1, 5),
        (2, 4),
        (2, 3),
        (4, 2),
        (5, 1),
    ]

    front = [0, 1, 2, 3, 4]

    distances = calculate_crowding_distance(
        objectives,
        front,
    )

    # Solutions with equal interior values receive
    # identical crowding-distance contributions.
    assert distances[1] == pytest.approx(distances[2])

def test_run_nsga2_tracks_diversity_when_enabled():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=8,
        generations=3,
        seed=42,
        track_diversity=True,
    )

    assert len(result["history"]) == 3

    for generation_stats in result["history"]:
        assert "unique_route_structures" in generation_stats
        assert "unique_objective_pairs" in generation_stats
        assert "unique_offspring_routes" in generation_stats
        assert "unique_combined_routes" in generation_stats


def test_run_nsga2_disables_diversity_tracking_by_default():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=8,
        generations=3,
        seed=42,
    )

    assert len(result["history"]) == 3

    for generation_stats in result["history"]:
        assert "unique_route_structures" not in generation_stats
        assert "unique_objective_pairs" not in generation_stats
        assert "unique_offspring_routes" not in generation_stats
        assert "unique_combined_routes" not in generation_stats

def test_diversity_tracking_does_not_change_nsga2_results():
    problem = load_test_problem()

    normal_result = run_nsga2(
        problem,
        population_size=10,
        generations=5,
        seed=42,
        track_diversity=False,
    )

    diagnostic_result = run_nsga2(
        problem,
        population_size=10,
        generations=5,
        seed=42,
        track_diversity=True,
    )

    normal_objectives = sorted(
        tuple(ind["objectives"])
        for ind in normal_result["population"]
    )

    diagnostic_objectives = sorted(
        tuple(ind["objectives"])
        for ind in diagnostic_result["population"]
    )

    assert normal_objectives == diagnostic_objectives

    assert len(normal_result["history"]) == 5
    assert len(diagnostic_result["history"]) == 5


def test_run_nsga2_with_randomized_decoder():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=10,
        generations=5,
        seed=42,
        randomized_decoder=True,
        decoder_alpha=1.0,
    )

    assert len(result["population"]) == 10
    assert len(result["history"]) == 5

    for individual in result["population"]:
        assert individual["solution"].validate(
            problem
        )["is_valid"]


def test_run_nsga2_randomized_decoder_reproducibility():
    problem = load_test_problem()

    first = run_nsga2(
        problem,
        population_size=10,
        generations=5,
        seed=42,
        randomized_decoder=True,
        decoder_alpha=1.0,
    )

    second = run_nsga2(
        problem,
        population_size=10,
        generations=5,
        seed=42,
        randomized_decoder=True,
        decoder_alpha=1.0,
    )

    first_routes = [
        individual["solution"].routes
        for individual in first["population"]
    ]

    second_routes = [
        individual["solution"].routes
        for individual in second["population"]
    ]

    assert first_routes == second_routes
    assert first["history"] == second["history"]


def test_run_nsga2_randomized_decoder_rejects_invalid_alpha():
    problem = load_test_problem()

    with pytest.raises(ValueError):
        run_nsga2(
            problem,
            population_size=8,
            generations=3,
            seed=42,
            randomized_decoder=True,
            decoder_alpha=1.5,
        )

def test_environmental_selection_prefers_unique_routes():

    objectives = [
        (1, 4),
        (2, 3),
        (3, 2),
        (4, 1),
    ]

    route_keys = [
        "route_A",
        "route_A",
        "route_B",
        "route_C",
    ]

    selected = environmental_selection(
        objectives,
        population_size=3,
        rng=random.Random(42),
        route_keys=route_keys,
    )

    selected_routes = [
        route_keys[index]
        for index in selected
    ]

    assert len(selected) == 3
    assert len(set(selected_routes)) == 3


def test_environmental_selection_fills_with_duplicates():

    objectives = [
        (1, 4),
        (2, 3),
        (3, 2),
        (4, 1),
    ]

    route_keys = [
        "route_A",
        "route_A",
        "route_B",
        "route_B",
    ]

    selected = environmental_selection(
        objectives,
        population_size=3,
        rng=random.Random(42),
        route_keys=route_keys,
    )

    selected_routes = [
        route_keys[index]
        for index in selected
    ]

    assert len(selected) == 3
    assert len(set(selected_routes)) == 2

def test_run_nsga2_without_route_diversity_preservation():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=42,
        preserve_route_diversity=False,
    )

    assert len(result["population"]) == 8
    assert len(result["history"]) == 5

    for individual in result["population"]:
        assert individual["solution"].validate(
            problem
        )["is_valid"]


def test_run_nsga2_rejects_invalid_route_diversity_flag():
    problem = load_test_problem()

    with pytest.raises(ValueError):
        run_nsga2(
            problem,
            population_size=8,
            generations=3,
            preserve_route_diversity=1,
        )

def test_environmental_selection_prefers_unique_routes():
    objectives = [
        (10, 20),
        (10, 20),
        (12, 18),
        (15, 15),
    ]

    route_keys = [
        "route_A",
        "route_A",
        "route_B",
        "route_C",
    ]

    selected = environmental_selection(
        objectives,
        population_size=3,
        rng=random.Random(42),
        route_keys=route_keys,
    )

    selected_routes = {
        route_keys[index]
        for index in selected
    }

    assert len(selected) == 3
    assert len(selected_routes) == 3


def test_environmental_selection_fills_population_with_duplicates():
    objectives = [
        (10, 20),
        (10, 20),
        (10, 20),
        (10, 20),
    ]

    route_keys = [
        "route_A",
        "route_A",
        "route_A",
        "route_A",
    ]

    selected = environmental_selection(
        objectives,
        population_size=3,
        rng=random.Random(42),
        route_keys=route_keys,
    )

    assert len(selected) == 3
    assert len(set(selected)) == 3


def test_environmental_selection_preserves_better_pareto_front():
    objectives = [
        (10, 10),
        (12, 12),
        (15, 15),
    ]

    route_keys = [
        "route_A",
        "route_B",
        "route_C",
    ]

    selected = environmental_selection(
        objectives,
        population_size=2,
        rng=random.Random(42),
        route_keys=route_keys,
    )

    assert 0 in selected
    assert 1 in selected
    assert 2 not in selected

def test_environmental_selection_does_not_skip_better_front_duplicates():

    objectives = [
        (1, 1),
        (1, 1),
        (2, 2),
    ]

    route_keys = [
        "route_A",
        "route_A",
        "route_B",
    ]

    selected = environmental_selection(
        objectives,
        population_size=2,
        rng=random.Random(42),
        route_keys=route_keys,
    )

    assert len(selected) == 2

    # Both members of the first front must be selected.
    assert set(selected) == {0, 1}

    # The unique route from the dominated front must not be selected.
    assert 2 not in selected


def test_nsga2_standard_configuration():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=42,
        preserve_route_diversity=False,
        inject_immigrants=False,
    )

    assert len(result["population"]) == 8
    assert len(result["history"]) == 5

    for individual in result["population"]:
        assert individual["solution"].validate(
            problem
        )["is_valid"]


def test_nsga2_uniqueness_only_configuration():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=42,
        preserve_route_diversity=True,
        inject_immigrants=False,
    )

    assert len(result["population"]) == 8
    assert len(result["history"]) == 5

    for individual in result["population"]:
        assert individual["solution"].validate(
            problem
        )["is_valid"]


def test_nsga2_full_diversity_configuration():
    problem = load_test_problem()

    result = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=42,
        preserve_route_diversity=True,
        inject_immigrants=True,
    )

    assert len(result["population"]) == 8
    assert len(result["history"]) == 5

    for individual in result["population"]:
        assert individual["solution"].validate(
            problem
        )["is_valid"]


def test_nsga2_immigrant_flag_rejects_invalid_values():
    problem = load_test_problem()

    with pytest.raises(ValueError):
        run_nsga2(
            problem,
            population_size=8,
            generations=3,
            inject_immigrants=1,
        )


def test_nsga2_default_immigrant_behavior_is_backward_compatible():
    problem = load_test_problem()

    default_result = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=123,
    )

    explicit_result = run_nsga2(
        problem,
        population_size=8,
        generations=5,
        seed=123,
        preserve_route_diversity=True,
        inject_immigrants=True,
    )

    default_objectives = [
        individual["objectives"]
        for individual in default_result["population"]
    ]

    explicit_objectives = [
        individual["objectives"]
        for individual in explicit_result["population"]
    ]

    assert default_objectives == explicit_objectives
