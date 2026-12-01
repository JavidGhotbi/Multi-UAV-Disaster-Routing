
from src.problem import Problem
from src.algorithms.nsga2 import run_nsga2


def main():
    problem = Problem.from_json(
        "data/instances/instance_medium.json"
    )

    result = run_nsga2(
        problem,
        population_size=50,
        generations=100,
        crossover_rate=0.9,
        mutation_rate=0.1,
        seed=42,
    )

    population = result["population"]
    pareto_front = result["pareto_front"]
    history = result["history"]

    print("\n========== NSGA-II RESULTS ==========")

    print(f"Population size: {len(population)}")
    print(f"Generations: {len(history)}")
    print(f"Pareto front size: {len(pareto_front)}")

    print("\n========== BEST OBJECTIVE VALUES ==========")

    best_makespan = min(
        individual["objectives"][0]
        for individual in population
    )

    best_weighted_arrival = min(
        individual["objectives"][1]
        for individual in population
    )

    print(f"Best Makespan: {best_makespan:.2f} minutes")
    print(
        f"Best Weighted Arrival Time: "
        f"{best_weighted_arrival:.2f}"
    )

    print("\n========== PARETO SOLUTIONS ==========")

    for index, individual in enumerate(pareto_front, start=1):

        makespan, weighted_arrival = individual["objectives"]

        print(f"\nSolution {index}")
        print(f"  Makespan: {makespan:.2f} minutes")
        print(f"  Weighted Arrival: {weighted_arrival:.2f}")
        print(
            f"  Total Energy: "
            f"{individual['total_energy_wh']:.2f} Wh"
        )

        print("  Drone routes:")

        for drone_id, trips in individual["solution"].routes.items():
            print(f"    Drone {drone_id}:")

            for trip_number, trip in enumerate(trips, start=1):
                print(f"      Trip {trip_number}: {trip}")

    if history:
        print("\n========== EVOLUTION SUMMARY ==========")

        print("First generation:")
        print(history[0])

        print("\nLast generation:")
        print(history[-1])


if __name__ == "__main__":
    main()
