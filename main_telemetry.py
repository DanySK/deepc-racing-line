#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.trajectory_generation import TrajectoryGeneration
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    
    obj = TrajectoryGeneration(
        racetrack="Silverstone",
        curvature_threshold_in=0.005,
        minimal_straight_length_in=50,
        minimal_velocity_in=30.0,
        initial_velocity_in=30.0,
        time_mutation_step_in=0.5,
        position_mutation_step_in=0.5,
        )

    obj.generate_setpoints()
    obj.setpoints.pop(1)
    obj.setpoints[2].disntance_from_start = 380.0
    obj.setpoints.pop(4)
    obj.setpoints.pop(4)
    obj.setpoints.pop(4)
    obj.setpoints[3].disntance_from_start = 415.0
    obj.setpoints.pop(7)
    obj.setpoints.pop(7)
    obj.setpoints.pop(7)
    obj.setpoints[6].disntance_from_start = 625.0
    obj.compute_constant_timestamp()

    solution = [0.0, 0.5, 
                0.0, 0.5, 
                0.0, 0.5,
                0.0, 0.5, 
                0.0, 0.5, 
                0.0, 0.5,
                0.0, 0.5, 
                0.0, 0.5]

    #for i in range(int(len(solution)//2)):
    #    obj.mutation_timestamp_fixed(i+1, solution[i*2])
    #    obj.mutation_shift_fixed(i+1, solution[i*2+1])

    obj.trajectory_update()

    obj.run_simulation({"track_upper_bound": 8.5, "max_tracking_error": 50.0, "force_simulation": True})
    car_is_on_track = obj.is_trajectory_on_the_track()
    if not car_is_on_track:
        print("Out of the track.")
    obj.add_visualization_list(True)
    obj.learning_visualization()

    velocity_list = [res.speed for res in obj.simulation_results]
    steering_list = [res.steering for res in obj.simulation_actions]
    throttle_list = [res.throttle if res.throttle > 0 else 0 for res in obj.simulation_actions]
    brake_list = [-res.throttle if res.throttle < 0 else 0 for res in obj.simulation_actions]
    time = np.arange(len(velocity_list)) / 100.0  # 100Hz sampling

    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axs[0].plot(time, velocity_list, label='Velocity')
    axs[0].set_ylabel('Velocity [m/s]')
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(time, steering_list, label='Steering', color='orange')
    axs[1].set_ylabel('Steering [rad]')
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(time, throttle_list, label='Throttle', color='green')
    axs[2].set_ylabel('Throttle')
    axs[2].legend()
    axs[2].grid(True)

    axs[3].plot(time, brake_list, label='Brake', color='red')
    axs[3].set_ylabel('Brake')
    axs[3].set_xlabel('Time [s]')
    axs[3].legend()
    axs[3].grid(True)

    plt.tight_layout()
    plt.show()

