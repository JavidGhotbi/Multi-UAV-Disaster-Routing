import math
import random


from src.encoding import (
    create_initial_population_chromosomes,
    create_random_chromosome,
    chromosome_to_solution,
    chromosome_to_solution_randomized,
)
from src.decoder import decode_solution
from src.genetic_operators import (
    order_crossover,
    swap_mutation,
    inversion_mutation,
    insertion_mutation,
    scramble_mutation,
)

def _canonical_route_key(solution):
    """
    Create a route key independent of drone IDs.

    Trip order and point order inside each trip
    are preserved.
    """

    drone_routes = []

    for trips in solution.routes.values():
        drone_route = tuple(
            tuple(trip)
            for trip in trips
        )
        drone_routes.append(drone_route)

    return tuple(sorted(drone_routes))

def dominates(objectives_a, objectives_b):
    """
    Return True if solution A dominates solution B.
    All objectives are assumed to be minimized.
    """

    if len(objectives_a) != len(objectives_b):
        raise ValueError("Objective vectors must have the same dimensions.")

    if not all(
        math.isfinite(value)
        for vector in (objectives_a, objectives_b)
        for value in vector
    ):
        raise ValueError("Objective values must be finite numbers.")

    no_worse = all(
        a <= b
        for a, b in zip(objectives_a, objectives_b)
    )

    strictly_better = any(
        a < b
        for a, b in zip(objectives_a, objectives_b)
    )

    return no_worse and strictly_better


def fast_non_dominated_sort(objectives):
    """
    Perform fast non-dominated sorting.

    Returns a list of Pareto fronts.
    Each front contains indices of solutions.
    """

    if not objectives:
        return []

    number_of_solutions = len(objectives)
    objective_count = len(objectives[0])

    if objective_count == 0:
        raise ValueError("Objective vectors cannot be empty.")

    for values in objectives:
        if len(values) != objective_count:
            raise ValueError(
                "All solutions must have the same number of objectives."
            )

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Objective values must be finite.")

    domination_count = [0] * number_of_solutions
    dominated_solutions = [
        [] for _ in range(number_of_solutions)
    ]

    # Compare every pair of solutions.
    for p in range(number_of_solutions):
        for q in range(p + 1, number_of_solutions):

            if dominates(objectives[p], objectives[q]):
                dominated_solutions[p].append(q)
                domination_count[q] += 1

            elif dominates(objectives[q], objectives[p]):
                dominated_solutions[q].append(p)
                domination_count[p] += 1

    # Identify the first Pareto front.
    first_front = [
        i
        for i in range(number_of_solutions)
        if domination_count[i] == 0
    ]

    fronts = [first_front]
    front_index = 0

    # Generate subsequent Pareto fronts.
    while front_index < len(fronts):

        next_front = []

        for p in fronts[front_index]:

            for q in dominated_solutions[p]:

                domination_count[q] -= 1

                if domination_count[q] == 0:
                    next_front.append(q)

        if next_front:
            fronts.append(next_front)

        front_index += 1

    return fronts



def calculate_crowding_distance(objectives, front):
    """
    Calculate crowding distance for solutions in one Pareto front.

    Solutions with equal objective values are treated as one group.
    All members of an objective-value group receive the same
    contribution from that objective.

    Boundary groups receive infinite crowding distance.
    Constant objectives do not contribute to crowding distance.
    """

    distances = {
        index: 0.0
        for index in front
    }

    if not front:
        return distances

    if len(front) <= 2:
        for index in front:
            distances[index] = float("inf")

        return distances

    objective_count = len(objectives[0])

    for objective_index in range(objective_count):

        # Group solutions by their value for this objective.
        groups = {}

        for index in front:
            value = objectives[index][objective_index]
            groups.setdefault(value, []).append(index)

        # Sort distinct objective values.
        sorted_values = sorted(groups)

        # A constant objective provides no diversity information.
        if len(sorted_values) <= 1:
            continue

        minimum = sorted_values[0]
        maximum = sorted_values[-1]
        objective_range = maximum - minimum

        # All solutions sharing a boundary value receive infinity.
        for index in groups[minimum]:
            distances[index] = float("inf")

        for index in groups[maximum]:
            distances[index] = float("inf")

        # Calculate contributions for interior groups.
        for position in range(1, len(sorted_values) - 1):

            current_value = sorted_values[position]
            previous_value = sorted_values[position - 1]
            next_value = sorted_values[position + 1]

            contribution = (
                next_value - previous_value
            ) / objective_range

            for index in groups[current_value]:

                if not math.isinf(distances[index]):
                    distances[index] += contribution

    return distances


def assign_front_ranks(fronts, population_size):
    """
    Assign a Pareto rank to each solution.

    Front 0 receives rank 0, front 1 receives rank 1, etc.
    """
    if (
        not isinstance(population_size, int)
        or isinstance(population_size, bool)
        or population_size < 0
    ):
        raise ValueError("population_size must be a non-negative integer.")

    ranks = [None] * population_size

    for rank, front in enumerate(fronts):
        for index in front:
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < population_size
            ):
                raise ValueError("Front contains an invalid solution index.")

            if ranks[index] is not None:
                raise ValueError("A solution cannot belong to multiple fronts.")

            ranks[index] = rank

    if any(rank is None for rank in ranks):
        raise ValueError("Fronts must contain every population member.")

    return ranks


def binary_tournament_selection(ranks, crowding_distances, rng=None):
    """
    Select one solution using binary tournament selection.

    Lower Pareto rank is preferred.
    If ranks are equal, higher crowding distance is preferred.
    Exact ties are broken randomly.

    crowding_distances can be a dictionary or a list.
    """
    population_size = len(ranks)

    if population_size < 2:
        raise ValueError("At least two solutions are required.")

    if len(crowding_distances) != population_size:
        raise ValueError(
            "Ranks and crowding distances must have equal lengths."
        )

    rng = rng if rng is not None else random.Random()

    first, second = rng.sample(range(population_size), 2)

    if ranks[first] < ranks[second]:
        return first

    if ranks[second] < ranks[first]:
        return second

    first_distance = crowding_distances[first]
    second_distance = crowding_distances[second]

    if first_distance > second_distance:
        return first

    if second_distance > first_distance:
        return second

    return rng.choice((first, second))


def environmental_selection(
    objectives,
    population_size,
    rng=None,
    route_keys=None,
):
    """
    Select the next generation using NSGA-II environmental selection.

    When route_keys are provided, structurally duplicate solutions
    are deprioritized to preserve route diversity.

    If the number of unique routes is insufficient, duplicates
    are accepted to maintain the requested population size.
    """

    rng = rng if rng is not None else random.Random(0)
    total_solutions = len(objectives)

    if (
        not isinstance(population_size, int)
        or isinstance(population_size, bool)
        or population_size < 1
    ):
        raise ValueError(
            "population_size must be a positive integer."
        )

    if population_size > total_solutions:
        raise ValueError(
            "population_size cannot exceed the number of available solutions."
        )

    if route_keys is not None and len(route_keys) != total_solutions:
        raise ValueError(
            "route_keys and objectives must have equal lengths."
        )

    fronts = fast_non_dominated_sort(objectives)

    # Without route keys, retain the original NSGA-II behavior.
    if route_keys is None:
        selected = []

        for front in fronts:
            remaining = population_size - len(selected)

            if remaining <= 0:
                break

            if len(front) <= remaining:
                selected.extend(front)
                continue

            distances = calculate_crowding_distance(
                objectives,
                front,
            )

            tie_breakers = {
                index: rng.random()
                for index in front
            }

            ordered_front = sorted(
                front,
                key=lambda index: (
                    -distances[index],
                    tie_breakers[index],
                )
            )

            selected.extend(ordered_front[:remaining])
            break

        return selected

    # Calculate crowding distances and order every front.
    ordered_fronts = []

    for front in fronts:
        distances = calculate_crowding_distance(
            objectives,
            front,
        )

        tie_breakers = {
            index: rng.random()
            for index in front
        }

        ordered_front = sorted(
            front,
            key=lambda index: (
                -distances[index],
                tie_breakers[index],
            )
        )

        ordered_fronts.append(ordered_front)

    # First pass: select unique route structures.
    # Select solutions front by front.
    # Within each front, prefer unique route structures.
    # If capacity remains, accept duplicates from the same front
    # before considering solutions from lower-ranked fronts.

    selected = []
    seen_routes = set()

    for front in ordered_fronts:

        front_unique = []
        front_duplicates = []

        for index in front:

            route_key = route_keys[index]

            if route_key in seen_routes:
                front_duplicates.append(index)
            else:
                front_unique.append(index)
                seen_routes.add(route_key)

        remaining = population_size - len(selected)

        if remaining <= 0:
            break

        # Prefer unique routes within this front.
        selected.extend(
            front_unique[:remaining]
        )

        remaining = population_size - len(selected)

        # Fill remaining slots with duplicates from this same front.
        if remaining > 0:
            selected.extend(
                front_duplicates[:remaining]
            )

        if len(selected) >= population_size:
            break

    return selected
   

def evaluate_chromosome(
    problem,
    chromosome,
    randomized_decoder=False,
    decoder_seed=None,
    alpha=1.0,
):
    """
    Decode and evaluate one permutation chromosome.

    The decoder can be either deterministic or randomized.
    """

    if randomized_decoder:
        solution = chromosome_to_solution_randomized(
            problem,
            chromosome,
            seed=decoder_seed,
            alpha=alpha,
        )
    else:
        solution = chromosome_to_solution(
            problem,
            chromosome,
        )

    metrics = decode_solution(problem, solution)

    return {
        "chromosome": list(chromosome),
        "solution": solution,
        "objectives": (
            metrics["makespan"],
            metrics["weighted_arrival_time"],
        ),
        "total_energy_wh": metrics["total_energy_wh"],
        "metrics": metrics,
    }


def _assign_rank_and_crowding(population):
    """
    Calculate Pareto ranks and crowding distances
    for every individual in a population.
    """

    objectives = [
        individual["objectives"]
        for individual in population
    ]

    fronts = fast_non_dominated_sort(objectives)

    ranks = assign_front_ranks(
        fronts,
        len(population),
    )

    crowding_distances = [0.0] * len(population)

    for front in fronts:
        distances = calculate_crowding_distance(
            objectives,
            front,
        )

        for index, distance in distances.items():
            crowding_distances[index] = distance

    for index, individual in enumerate(population):
        individual["rank"] = ranks[index]
        individual["crowding_distance"] = (
            crowding_distances[index]
        )

    return fronts


def run_nsga2(
    problem,
    population_size=50,
    generations=100,
    crossover_rate=0.9,
    mutation_rate=0.1,
    seed=None,
    track_diversity=False,
    randomized_decoder=False,
    decoder_alpha=1.0,
    preserve_route_diversity=True,
    inject_immigrants=None,
    max_evaluations=None
):
    """
    Run the NSGA-II algorithm for the multi-UAV
    multi-trip disaster relief routing problem.

    Returns:
        population: final population
        pareto_front: non-dominated final solutions
        history: best objective values per generation
    """

    if population_size < 2:
        raise ValueError(
            "population_size must be at least 2."
        )

    if generations < 0:
        raise ValueError(
            "generations must be non-negative."
        )

    if not 0 <= crossover_rate <= 1:
        raise ValueError(
            "crossover_rate must be between 0 and 1."
        )

    if not 0 <= mutation_rate <= 1:
        raise ValueError(
            "mutation_rate must be between 0 and 1."
        )
    if max_evaluations is not None:
        if (
            not isinstance(max_evaluations, int)
            or isinstance(max_evaluations, bool)
            or max_evaluations < population_size
        ):
            raise ValueError(
                "max_evaluations must be an integer "
                "greater than or equal to population_size."
            )
    if not isinstance(randomized_decoder, bool):
        raise ValueError(
            "randomized_decoder must be a boolean."
        )
    if not isinstance(preserve_route_diversity, bool):
        raise ValueError(
            "preserve_route_diversity must be a boolean."
        )
    if inject_immigrants is None:
        inject_immigrants = preserve_route_diversity

    if not isinstance(inject_immigrants, bool):
        raise ValueError(
            "inject_immigrants must be a boolean or None."
        )
    if (
        not isinstance(decoder_alpha, (int, float))
        or isinstance(decoder_alpha, bool)
        or not math.isfinite(decoder_alpha)
        or not 0.0 <= decoder_alpha <= 1.0
    ):
        raise ValueError(
            "decoder_alpha must be between 0 and 1."
        )
    
    rng = random.Random(seed)

    # -------------------------------------------------
    # 1. Initial population
    # -------------------------------------------------

    population = []

    initial_chromosomes = create_initial_population_chromosomes(
        problem,
        population_size=population_size,
        seed=rng.randint(0, 2**32 - 1),
    )
    total_evaluations = 0
    for chromosome in initial_chromosomes:

        individual = evaluate_chromosome(
            problem,
            chromosome,
            randomized_decoder=randomized_decoder,
            decoder_seed=(
                rng.randint(0, 2**32 - 1)
                if randomized_decoder
                else None
            ),
            alpha=decoder_alpha,
        )

        population.append(individual)
        total_evaluations += 1
    # Assign ranks and crowding distances.
    _assign_rank_and_crowding(population)

    history = []

    # -------------------------------------------------
    # 2. Evolutionary loop
    # -------------------------------------------------

    for generation in range(generations):
        evaluations_before_generation = total_evaluations
        offspring = []

        while (
            len(offspring) < population_size
            and (
                max_evaluations is None
                or total_evaluations < max_evaluations
            )
        ):

            # Binary tournament selection.
            parent1_index = binary_tournament_selection(
                [ind["rank"] for ind in population],
                [ind["crowding_distance"] for ind in population],
                rng,
            )

            parent2_index = binary_tournament_selection(
                [ind["rank"] for ind in population],
                [ind["crowding_distance"] for ind in population],
                rng,
            )

            parent1 = population[parent1_index]["chromosome"]
            parent2 = population[parent2_index]["chromosome"]

            # Crossover.
            if rng.random() < crossover_rate:

                child1, child2 = order_crossover(
                    parent1,
                    parent2,
                    seed=rng.randint(0, 2**32 - 1),
                )

            else:
                child1 = list(parent1)
                child2 = list(parent2)

            # Mutation: choose one operator per child.
           # Mutation: randomly select one of four operators.
            mutated_children = []

            mutation_operators = (
                swap_mutation,
                inversion_mutation,
                insertion_mutation,
                scramble_mutation,
            )

            for child in (child1, child2):

                mutation_operator = rng.choice(mutation_operators)

                mutated = mutation_operator(
                    child,
                    mutation_rate=mutation_rate,
                    seed=rng.randint(0, 2**32 - 1),
                )

                mutated_children.append(mutated)

            # Evaluate children.


            for chromosome in mutated_children:

                if (
                    max_evaluations is not None
                    and total_evaluations >= max_evaluations
                ):
                    break

                individual = evaluate_chromosome(
                    problem,
                    chromosome,
                    randomized_decoder=randomized_decoder,
                    decoder_seed=(
                        rng.randint(0, 2**32 - 1)
                        if randomized_decoder
                        else None
                    ),
                    alpha=decoder_alpha,
                )

                offspring.append(individual)
                total_evaluations += 1

                if len(offspring) == population_size:
                    break

        # -------------------------------------------------
        # 3. Measure diversity (optional)
        # -------------------------------------------------

        if track_diversity:

            offspring_unique_routes = set()

            for individual in offspring:
                drone_routes = []

                for trips in individual["solution"].routes.values():
                    drone_routes.append(
                        tuple(tuple(trip) for trip in trips)
                    )

                offspring_unique_routes.add(
                    tuple(sorted(drone_routes))
                )

            combined_unique_routes = set()

            for individual in population + offspring:
                drone_routes = []

                for trips in individual["solution"].routes.values():
                    drone_routes.append(
                        tuple(tuple(trip) for trip in trips)
                    )

                combined_unique_routes.add(
                    tuple(sorted(drone_routes))
                )

   
        combined_population = population + offspring

        combined_objectives = [
            individual["objectives"]
            for individual in combined_population
        ]

        # -------------------------------------------------
        # 4. Elitist environmental selection
        # -------------------------------------------------

        # Create canonical route keys for the combined population.

        # -------------------------------------------------
        # 4. Elitist environmental selection
        # -------------------------------------------------

        if preserve_route_diversity or inject_immigrants:

            combined_route_keys = [
                _canonical_route_key(individual["solution"])
                for individual in combined_population
            ]

            # -------------------------------------------------
            # 4.1. Optional immigrant injection
            # -------------------------------------------------

            if inject_immigrants:

                known_route_keys = set(combined_route_keys)
                immigrants = []

                max_immigrant_attempts = population_size * 2
                immigrant_attempts = 0

                while (
                    len(known_route_keys) < population_size
                    and immigrant_attempts < max_immigrant_attempts
                    and (
                        max_evaluations is None
                        or total_evaluations < max_evaluations
                    )
                ):

                    immigrant_attempts += 1

                    new_chromosome = create_random_chromosome(
                        problem,
                        seed=rng.randint(0, 2**32 - 1),
                    )

                    immigrant = evaluate_chromosome(
                        problem,
                        new_chromosome,
                        randomized_decoder=randomized_decoder,
                        decoder_seed=(
                            rng.randint(0, 2**32 - 1)
                            if randomized_decoder
                            else None
                        ),
                        alpha=decoder_alpha,
                    )
                    total_evaluations += 1
                    route_key = _canonical_route_key(
                        immigrant["solution"]
                    )

                    if route_key not in known_route_keys:

                        known_route_keys.add(route_key)
                        immigrants.append(immigrant)

                if immigrants:

                    combined_population.extend(immigrants)

                    combined_objectives = [
                        individual["objectives"]
                        for individual in combined_population
                    ]

                    combined_route_keys = [
                        _canonical_route_key(individual["solution"])
                        for individual in combined_population
                    ]

            # -------------------------------------------------
            # 4.2. Environmental selection
            # -------------------------------------------------

            selected_indices = environmental_selection(
                combined_objectives,
                population_size,
                rng=rng,
                route_keys=(
                    combined_route_keys
                    if preserve_route_diversity
                    else None
                ),
            )

        else:

            # Standard NSGA-II environmental selection.
            selected_indices = environmental_selection(
                combined_objectives,
                population_size,
                rng=rng,
            )

        


        population = [
            combined_population[index]
            for index in selected_indices
        ]
        # Recalculate ranks and crowding distances.
        _assign_rank_and_crowding(population)

        # -------------------------------------------------
        # 5. Record generation statistics
        # -------------------------------------------------

        generation_stats = {
            "generation": generation + 1,
            "best_makespan": min(
                ind["objectives"][0]
                for ind in population
            ),
            "best_weighted_arrival": min(
                ind["objectives"][1]
                for ind in population
            ),
            "pareto_size": sum(
                1 for ind in population
                if ind["rank"] == 0
            ),
            "generation_evaluations": (
                 total_evaluations - evaluations_before_generation
            ),
             "total_evaluations": total_evaluations,
        }

        if track_diversity:

            unique_routes = set()

            for individual in population:
                drone_routes = []

                for trips in individual["solution"].routes.values():
                    drone_routes.append(
                        tuple(tuple(trip) for trip in trips)
                    )

                canonical_routes = tuple(sorted(drone_routes))
                unique_routes.add(canonical_routes)

            unique_objectives = {
                (
                    round(float(ind["objectives"][0]), 10),
                    round(float(ind["objectives"][1]), 10),
                )
                for ind in population
            }

            generation_stats.update({
                "unique_route_structures": len(unique_routes),
                "unique_objective_pairs": len(unique_objectives),
                "unique_offspring_routes": len(offspring_unique_routes),
                "unique_combined_routes": len(combined_unique_routes),
            })

        history.append(generation_stats)
        if (
            max_evaluations is not None
            and total_evaluations >= max_evaluations
        ):
            break        
    # -------------------------------------------------
    # 6. Extract final Pareto front
    # -------------------------------------------------

    final_fronts = fast_non_dominated_sort([
        individual["objectives"]
        for individual in population
    ])

    pareto_front = [
        population[index]
        for index in final_fronts[0]
    ]

    return {
        "population": population,
        "pareto_front": pareto_front,
        "history": history,
        "total_evaluations": total_evaluations,
    }
