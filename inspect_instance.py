
import json
import numpy as np

with open(
    "data/instances/instance_small.json",
    "r",
    encoding="utf-8"
) as file:
    data = json.load(file)

coordinates = np.array(data["coordinates"])
distances = np.array(data["distance_matrix"])
times = np.array(data["time_matrix"])
energies = np.array(data["energy_matrix"])

print("Depot coordinates:", coordinates[0])

print("\nCoordinates of service locations:")
for i in range(1, len(coordinates)):
    print(f"Point {i}: {coordinates[i]}")

print("\nDistance matrix:")
print(np.round(distances, 2))

print("\nFlight time matrix (minutes):")
print(np.round(times, 2))

print("\nEnergy matrix (Wh):")
print(np.round(energies, 2))
