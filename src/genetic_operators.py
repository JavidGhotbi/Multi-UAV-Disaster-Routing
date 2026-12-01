
import random

from src.encoding import validate_chromosome


def order_crossover(parent1, parent2, seed=None):
    """
    Order Crossover (OX) for permutation chromosomes.
    """

    if len(parent1) != len(parent2):
        raise ValueError("Parents must have equal lengths.")

    if set(parent1) != set(parent2):
        raise ValueError("Parents must contain the same genes.")

    rng = random.Random(seed)
    size = len(parent1)

    if size < 2:
        return list(parent1), list(parent2)

    left, right = sorted(rng.sample(range(size), 2))

    def create_child(first, second):

        child = [None] * size

        child[left:right + 1] = first[left:right + 1]

        selected = set(child[left:right + 1])

        remaining = [
            gene for gene in second
            if gene not in selected
        ]

        positions = (
            list(range(right + 1, size))
            + list(range(0, left))
        )

        for position, gene in zip(positions, remaining):
            child[position] = gene

        return child

    child1 = create_child(parent1, parent2)
    child2 = create_child(parent2, parent1)

    return child1, child2


def swap_mutation(chromosome, mutation_rate=0.1, seed=None):
    """Swap two genes with the specified probability."""

    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")

    rng = random.Random(seed)
    mutated = list(chromosome)

    if len(mutated) >= 2 and rng.random() < mutation_rate:
        i, j = rng.sample(range(len(mutated)), 2)
        mutated[i], mutated[j] = mutated[j], mutated[i]

    return mutated


def inversion_mutation(chromosome, mutation_rate=0.1, seed=None):
    """Reverse a randomly selected segment."""

    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")

    rng = random.Random(seed)
    mutated = list(chromosome)

    if len(mutated) >= 2 and rng.random() < mutation_rate:
        i, j = sorted(rng.sample(range(len(mutated)), 2))
        mutated[i:j + 1] = reversed(mutated[i:j + 1])

    return mutated

def insertion_mutation(chromosome, mutation_rate=0.1, seed=None):
    """
    Remove one gene and insert it at another position.
    """

    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")

    rng = random.Random(seed)
    mutated = list(chromosome)

    if len(mutated) >= 2 and rng.random() < mutation_rate:
        source, target = rng.sample(range(len(mutated)), 2)

        gene = mutated.pop(source)
        mutated.insert(target, gene)

    return mutated

def scramble_mutation(chromosome, mutation_rate=0.1, seed=None):
    """
    Randomly shuffle the genes inside a selected segment.
    """

    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")

    rng = random.Random(seed)
    mutated = list(chromosome)

    if len(mutated) >= 2 and rng.random() < mutation_rate:
        start, end = sorted(
            rng.sample(range(len(mutated)), 2)
        )

        segment = mutated[start:end + 1]
        rng.shuffle(segment)

        mutated[start:end + 1] = segment

    return mutated