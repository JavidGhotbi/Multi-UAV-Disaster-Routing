
from src.data_generator import (
    generate_instance,
    save_instance
)


def main():
    instance = generate_instance(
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
    )

    save_instance(
        instance,
        "data/instances/instance_small.json"
    )

    print("\n--- Instance Summary ---")

    print(
        "Number of points:",
        instance["parameters"]["num_points"]
    )

    print(
        "Number of drones:",
        instance["parameters"]["num_drones"]
    )

    print(
        "Demands:",
        instance["demands"]
    )

    print(
        "Priorities:",
        instance["priorities"]
    )

    print(
        "Distance matrix shape:",
        len(instance["distance_matrix"]),
        "x",
        len(instance["distance_matrix"])
    )


if __name__ == "__main__":
    main()
