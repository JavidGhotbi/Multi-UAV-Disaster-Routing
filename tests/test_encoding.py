from src.encoding import create_initial_population_chromosomes
import pytest
from src.encoding import chromosome_to_solution_randomized
from src.problem import Problem
from src.encoding import (
    validate_chromosome,
    create_random_chromosome,
    chromosome_to_solution,
    solution_to_chromosome,
)
from src.initial_solution import generate_initial_solution


def load_problem():
    return Problem.from_json(
        "data/instances/instance_small.json"
    )


def test_valid_chromosome():
    problem = load_problem()

    chromosome = list(range(1, 11))

    assert validate_chromosome(problem, chromosome)


def test_invalid_chromosome_with_duplicate():
    problem = load_problem()

    chromosome = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9]

    assert not validate_chromosome(problem, chromosome)


def test_random_chromosome():
    problem = load_problem()

    chromosome = create_random_chromosome(
        problem, seed=42
    )

    assert validate_chromosome(problem, chromosome)


def test_chromosome_decoding():
    problem = load_problem()

    chromosome = [4, 9, 6, 5, 2, 8, 3, 7, 10, 1]

    solution = chromosome_to_solution(
        problem, chromosome
    )

    assert solution.validate(problem)["is_valid"]


def test_solution_to_chromosome():
    problem = load_problem()

    solution = generate_initial_solution(
        problem, seed=42
    )

    chromosome = solution_to_chromosome(solution)

    assert validate_chromosome(problem, chromosome)


def test_invalid_chromosome_raises_error():
    problem = load_problem()

    chromosome = [1, 2, 3]

    with pytest.raises(ValueError):
        chromosome_to_solution(problem, chromosome)

def test_initial_chromosome_population_preserves_permutations():
    problem = load_problem()

    population = create_initial_population_chromosomes(
        problem,
        population_size=12,
        seed=42,
    )

    assert len(population) == 12

    for chromosome in population:
        assert sorted(chromosome) == list(
            range(1, problem.num_points + 1)
        )


def test_initial_chromosome_population_is_reproducible():
    problem = load_problem()

    first = create_initial_population_chromosomes(
        problem,
        population_size=12,
        seed=42,
    )

    second = create_initial_population_chromosomes(
        problem,
        population_size=12,
        seed=42,
    )

    assert first == second


def test_initial_chromosome_population_rejects_invalid_size():
    problem = load_problem()

    with pytest.raises(ValueError):
        create_initial_population_chromosomes(
            problem,
            population_size=0,
        )


def test_randomized_chromosome_decoding_is_valid():
    problem = load_problem()

    chromosome = list(range(1, problem.num_points + 1))

    solution = chromosome_to_solution_randomized(
        problem,
        chromosome,
        seed=42,
    )

    assert solution.validate(problem)["is_valid"]


def test_randomized_decoder_is_reproducible():
    problem = load_problem()

    chromosome = list(range(1, problem.num_points + 1))

    first = chromosome_to_solution_randomized(
        problem,
        chromosome,
        seed=42,
    )

    second = chromosome_to_solution_randomized(
        problem,
        chromosome,
        seed=42,
    )

    assert first.routes == second.routes


def test_randomized_decoder_supports_different_seeds():
    problem = load_problem()

    chromosome = list(range(1, problem.num_points + 1))

    solutions = [
        chromosome_to_solution_randomized(
            problem,
            chromosome,
            seed=seed,
            alpha=1.0,
        )
        for seed in range(10)
    ]

    for solution in solutions:
        assert solution.validate(problem)["is_valid"]


def test_randomized_decoder_rejects_invalid_alpha():
    problem = load_problem()

    chromosome = list(range(1, problem.num_points + 1))

    with pytest.raises(ValueError):
        chromosome_to_solution_randomized(
            problem,
            chromosome,
            seed=42,
            alpha=1.5,
        )
