#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
from source.learning_setpoint import LearningSetPoint
from source.universal_setpoint import Universal_SetPoint
from source.learning_universal_setpoint import LearningUniversalSetPoint
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # Set numpy random seed for reproducibility
    rng = np.random.default_rng(2)
    
    obj = LearningUniversalSetPoint("IMS")
    ##################
    ### CONSTANTS ####
    obj.curvature_threshold = 0.001
    obj.minimal_straight_length = 100
    obj.minimal_velocity = 50.0
    obj.initial_velocity = 50.0
    obj.timeshare_max = 0.2
    ### CONSTANTS ####
    ##################

    laptime_list = []
    state_rss = np.inf
    obj.generate_setpoints()
    set_points_number = len(obj.setpoints)

    # 1800 attemmpts for 12 Hours
    number_of_attempts = 1500
    random_ints = list(rng.integers(0, set_points_number, number_of_attempts))
    random_doubles = list(rng.uniform(0.0,1.0, number_of_attempts))
    random_doubles_for_action = list(rng.uniform(0.0,1.0, number_of_attempts))

    random_ints = list(rng.integers(0, set_points_number, number_of_attempts)) + random_ints
    random_doubles = list(rng.uniform(0.0,1.0, number_of_attempts)) + random_doubles
    random_doubles_for_action = list(rng.uniform(0.0,1.0, number_of_attempts)) + random_doubles_for_action

    
    for i in range(2999):
        action = float(random_doubles_for_action.pop())
        is_the_timestamp_mutation = i < 500 or action < 0.5

        if is_the_timestamp_mutation:
            obj.mutation_timestamp(int(random_ints.pop()), float(random_doubles.pop()))
        else:
            obj.mutation_shift(int(random_ints.pop()), float(random_doubles.pop()))

        new_laptime = obj.trajectory_update()
        obj.run_simulation(max_tracking_error=50.0)
        car_is_on_track = obj.is_trajectory_on_the_track()
        new_rss = obj.rss

        if is_the_timestamp_mutation:
            if car_is_on_track:
                laptime_list.append(new_laptime)
                obj.add_visualization_list(True)
                state_rss = new_rss
                continue
        else:
            if new_rss < state_rss and car_is_on_track:
                state_rss = obj.rss
                obj.add_visualization_list(True)
                laptime_list.append(laptime_list[-1])
                continue

        obj.restore_last_mutation()
        if laptime_list:
            laptime_list.append(laptime_list[-1])


    # Plot the lap time list
    plt.figure(figsize=(10, 6))
    plt.plot(laptime_list, marker='o', linestyle='-', color='b')
    plt.xlabel('Number of simulation')
    plt.ylabel('Lap Time, s')
    plt.yscale('log')
    plt.grid(True)
    plt.savefig("img/mix_progress.pdf")

    # Generate anilmation
    obj.visualization_list = obj.visualization_list[-1:]
    obj.learning_visualization()

