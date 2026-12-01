
import numpy as np

from src.data_generator import generate_instance


def test_instance_dimensions():
    instance = generate_instance(seed=42)

    n = instance["parameters"]["num_points"] + 1

    assert len(instance["coordinates"]) == n
    assert len(instance["distance_matrix"]) == n
    assert len(instance["time_matrix"]) == n
    assert len(instance["energy_matrix"]) == n


def test_distance_matrix_properties():
    instance = generate_instance(seed=42)

    distances = np.array(instance["distance_matrix"])

    # Distance from a node to itself must be zero.
    assert np.allclose(np.diag(distances), 0)

    # The base scenario uses symmetric distances.
    assert np.allclose(distances, distances.T)


def test_time_matrix_properties():
    instance = generate_instance(seed=42)

    times = np.array(instance["time_matrix"])

    assert np.allclose(np.diag(times), 0)
    assert np.all(times >= 0)


def test_energy_matrix_properties():
    instance = generate_instance(seed=42)

    energies = np.array(instance["energy_matrix"])

    assert np.allclose(np.diag(energies), 0)
    assert np.all(energies >= 0)


def test_demands_and_priorities():
    instance = generate_instance(seed=42)

    capacity = instance["parameters"]["capacity_kg"]

    assert len(instance["demands"]) == 10
    assert all(1 <= q <= capacity for q in instance["demands"])

    assert all(
        priority in [1, 3, 5]
        for priority in instance["priorities"]
    )


def test_single_point_round_trip_energy():
    instance = generate_instance(seed=42)

    energy = np.array(instance["energy_matrix"])
    battery = instance["parameters"]["battery_wh"]

    for i in range(1, len(energy)):
        round_trip_energy = energy[0, i] + energy[i, 0]

        assert round_trip_energy <= battery


def test_reproducibility():
    first = generate_instance(seed=42)
    second = generate_instance(seed=42)

    assert first["coordinates"] == second["coordinates"]
    assert first["demands"] == second["demands"]
    assert first["priorities"] == second["priorities"]
