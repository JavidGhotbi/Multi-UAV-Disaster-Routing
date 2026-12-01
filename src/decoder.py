
def decode_solution(problem, solution):
    """
    Converts a multi-drone, multi-trip solution into a schedule
    and calculates its objective values.

    Assumptions:
    - Every drone starts at time zero.
    - Every drone starts with a full battery and loaded payload.
    - Loading and recharging take a fixed time after each trip,
      except after the final trip.
    - Each point is serviced exactly once.
    """

    # First, make sure the proposed solution is feasible.
    validation = solution.validate(problem)

    if not validation["is_valid"]:
        details = "\n".join(validation["violations"])
        raise ValueError(
            f"Cannot decode an invalid solution:\n{details}"
        )

    arrival_times = {}
    service_start_times = {}
    service_end_times = {}

    trip_details = {}
    drone_completion_times = {}

    total_energy = 0.0

    # Process each drone independently.
    for drone_id in range(problem.num_drones):

        current_time = 0.0
        trip_details[drone_id] = []

        drone_trips = solution.routes[drone_id]

        for trip_number, trip in enumerate(drone_trips, start=1):

            trip_start = current_time
            time_now = trip_start

            previous_node = problem.depot
            trip_energy = 0.0

            # Visit all points in the current trip.
            for point in trip:

                # Flight from the previous node to this point.
                flight_time = problem.times[previous_node, point]
                flight_energy = problem.energies[previous_node, point]

                time_now += flight_time
                trip_energy += flight_energy

                # Record arrival and service times.
                arrival_times[point] = time_now
                service_start_times[point] = time_now

                service_time = problem.service_times[point - 1]
                time_now += service_time

                service_end_times[point] = time_now

                previous_node = point

            # Return from the last point to the depot.
            return_time = problem.times[previous_node, problem.depot]
            return_energy = problem.energies[
                previous_node, problem.depot
            ]

            time_now += return_time
            trip_energy += return_energy

            trip_completion = time_now
            total_energy += trip_energy

            # Save the current trip's schedule.
            trip_details[drone_id].append({
                "trip_number": trip_number,
                "points": list(trip),
                "start_time": trip_start,
                "completion_time": trip_completion,
                "duration": trip_completion - trip_start,
                "energy_wh": trip_energy,
            })

            # The next trip starts after loading and recharging.
            current_time = trip_completion + problem.loading_time

        # The final completion time of this drone.
        if drone_trips:
            drone_completion_times[drone_id] = (
                trip_details[drone_id][-1]["completion_time"]
            )
        else:
            drone_completion_times[drone_id] = 0.0

    # Objective 1: Minimize the overall completion time.
    makespan = max(drone_completion_times.values(), default=0.0)

    # Objective 2: Minimize the weighted arrival time.
    weighted_arrival_time = sum(
        problem.priorities[point - 1] * arrival_times[point]
        for point in range(1, problem.num_points + 1)
    )

    return {
        "arrival_times": arrival_times,
        "service_start_times": service_start_times,
        "service_end_times": service_end_times,
        "trip_details": trip_details,
        "drone_completion_times": drone_completion_times,
        "makespan": makespan,
        "weighted_arrival_time": weighted_arrival_time,
        "total_energy_wh": total_energy,
    }
