
import json
from pathlib import Path

import numpy as np


def generate_instance(
    num_points=10,
    num_drones=2,
    area_size_km=10,
    capacity_kg=10,
    speed_kmh=60,
    average_power_w=500,
    battery_wh=150,
    loading_time_min=5,
    service_time_min=3,
    seed=42,
):
    """
    Generate a complete-graph multi-UAV test instance.

    Node 0 is the central depot.
    Nodes 1..n are emergency service locations.
    """

    rng = np.random.default_rng(seed)

    # Depot is located at the center of the square region.
    depot = np.array([area_size_km / 2, area_size_km / 2])

    # Generate coordinates for service locations.
    coordinates = [depot]

    for _ in range(num_points):
        while True:
            point = rng.uniform(0, area_size_km, size=2)

            distance_to_depot = np.linalg.norm(point - depot)

            # Round-trip energy for serving this point alone.
            round_trip_time = (
                2 * distance_to_depot / speed_kmh * 60
            )

            round_trip_energy = (
                average_power_w * round_trip_time / 60
            )

            if round_trip_energy <= battery_wh:
                coordinates.append(point)
                break

    coordinates = np.array(coordinates)

    # Generate demand and priority for each service location.
    demands = rng.integers(
        low=1,
        high=capacity_kg + 1,
        size=num_points
    )

    priorities = rng.choice(
        [1, 3, 5],
        size=num_points,
        p=[0.40, 0.35, 0.25]
    )

    service_times = np.full(
        num_points,
        service_time_min,
        dtype=float
    )

    # Build complete distance, flight-time and energy matrices.
    num_nodes = num_points + 1

    distances = np.zeros((num_nodes, num_nodes))
    flight_times = np.zeros((num_nodes, num_nodes))
    energy = np.zeros((num_nodes, num_nodes))

    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                continue

            distance = np.linalg.norm(
                coordinates[i] - coordinates[j]
            )

            time = distance / speed_kmh * 60
            energy_value = average_power_w * time / 60

            distances[i, j] = distance
            flight_times[i, j] = time
            energy[i, j] = energy_value

    # Store all instance data.
    instance = {
        "parameters": {
            "num_points": num_points,
            "num_drones": num_drones,
            "area_size_km": area_size_km,
            "capacity_kg": capacity_kg,
            "speed_kmh": speed_kmh,
            "average_power_w": average_power_w,
            "battery_wh": battery_wh,
            "loading_time_min": loading_time_min,
            "service_time_min": service_time_min,
            "seed": seed,
        },
        "coordinates": coordinates.tolist(),
        "demands": demands.tolist(),
        "priorities": priorities.tolist(),
        "service_times": service_times.tolist(),
        "distance_matrix": distances.tolist(),
        "time_matrix": flight_times.tolist(),
        "energy_matrix": energy.tolist(),
    }

    return instance


def save_instance(instance, output_path):
    """Save an instance as a JSON file."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            instance,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"Instance saved to: {path}")
