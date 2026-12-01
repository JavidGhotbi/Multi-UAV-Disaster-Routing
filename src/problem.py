
import json
from pathlib import Path

import numpy as np


class Problem:
    """Stores the data and parameters of the multi-UAV routing problem."""

    def __init__(self, data):
        params = data["parameters"]

        self.num_points = params["num_points"]
        self.num_drones = params["num_drones"]

        self.capacity = params["capacity_kg"]
        self.speed = params["speed_kmh"]
        self.battery = params["battery_wh"]

        self.loading_time = params["loading_time_min"]
        self.average_power = params["average_power_w"]

        self.coordinates = np.array(data["coordinates"], dtype=float)
        self.demands = np.array(data["demands"], dtype=float)
        self.priorities = np.array(data["priorities"], dtype=float)
        self.service_times = np.array(
            data["service_times"], dtype=float
        )

        self.distances = np.array(
            data["distance_matrix"], dtype=float
        )
        self.times = np.array(
            data["time_matrix"], dtype=float
        )
        self.energies = np.array(
            data["energy_matrix"], dtype=float
        )

        self.num_nodes = self.num_points + 1
        self.depot = 0

    @classmethod
    def from_json(cls, file_path):
        """Create a Problem instance from a JSON file."""

        path = Path(file_path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        return cls(data)

    def summary(self):
        """Return a short description of the problem."""

        return {
            "points": self.num_points,
            "drones": self.num_drones,
            "capacity": self.capacity,
            "battery": self.battery,
            "nodes": self.num_nodes,
        }
