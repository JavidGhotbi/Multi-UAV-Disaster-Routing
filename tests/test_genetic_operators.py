from src.genetic_operators import (
    order_crossover,
    swap_mutation,
    inversion_mutation,
    insertion_mutation,
    scramble_mutation,
)

def test_order_crossover_preserves_permutations():
    parent1 = [1, 2, 3, 4, 5, 6]
    parent2 = [6, 5, 4, 3, 2, 1]

    child1, child2 = order_crossover(
        parent1, parent2, seed=42
    )

    assert sorted(child1) == sorted(parent1)
    assert sorted(child2) == sorted(parent2)


def test_order_crossover_is_reproducible():
    parent1 = [1, 2, 3, 4, 5, 6]
    parent2 = [6, 5, 4, 3, 2, 1]

    result1 = order_crossover(parent1, parent2, seed=42)
    result2 = order_crossover(parent1, parent2, seed=42)

    assert result1 == result2


def test_swap_mutation_preserves_permutation():
    chromosome = [1, 2, 3, 4, 5]

    result = swap_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42
    )

    assert sorted(result) == sorted(chromosome)


def test_inversion_mutation_preserves_permutation():
    chromosome = [1, 2, 3, 4, 5]

    result = inversion_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42
    )

    assert sorted(result) == sorted(chromosome)


def test_zero_mutation_rate():
    chromosome = [1, 2, 3, 4, 5]

    assert swap_mutation(
        chromosome, mutation_rate=0
    ) == chromosome

    assert inversion_mutation(
        chromosome, mutation_rate=0
    ) == chromosome

def test_insertion_mutation_preserves_permutation():
    chromosome = [1, 2, 3, 4, 5, 6]

    result = insertion_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    assert sorted(result) == sorted(chromosome)


def test_insertion_mutation_is_reproducible():
    chromosome = [1, 2, 3, 4, 5, 6]

    result1 = insertion_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    result2 = insertion_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    assert result1 == result2


def test_scramble_mutation_preserves_permutation():
    chromosome = [1, 2, 3, 4, 5, 6]

    result = scramble_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    assert sorted(result) == sorted(chromosome)


def test_scramble_mutation_is_reproducible():
    chromosome = [1, 2, 3, 4, 5, 6]

    result1 = scramble_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    result2 = scramble_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    assert result1 == result2


def test_zero_mutation_rate_for_new_operators():
    chromosome = [1, 2, 3, 4, 5]

    assert insertion_mutation(
        chromosome,
        mutation_rate=0,
    ) == chromosome

    assert scramble_mutation(
        chromosome,
        mutation_rate=0,
    ) == chromosome


def test_new_mutations_do_not_modify_original_chromosome():
    chromosome = [1, 2, 3, 4, 5, 6]
    original = chromosome.copy()

    insertion_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    scramble_mutation(
        chromosome,
        mutation_rate=1.0,
        seed=42,
    )

    assert chromosome == original