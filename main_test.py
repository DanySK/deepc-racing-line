#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
from source.learning_setpoint import LearningSetPoint
import numpy as np

if __name__ == "__main__":
    # Set numpy random seed for reproducibility
    np.random.seed(1)

    obj = LearningSetPoint("IMS")
    ##################
    ### CONSTANTS ####
    obj.curvature_threshold = 0.001
    obj.minimal_straight_length = 100
    obj.minimal_velocity = 50.0
    obj.initial_velocity = 50.0
    ### CONSTANTS ####
    ##################

    obj.generate_setpoints()
    default_laptime = obj.trajectory_update()

    number_of_attempts = 10
    random_numbers = []
    for each in obj.setpoints:
        upper = each.max_timestamp
        random_shift = np.random.uniform(upper*0.95, upper, size=1000)
        random_numbers.append(random_shift)

    for i in range(number_of_attempts):
        for idx, each in enumerate(obj.setpoints):
            each.set_shift(0.0, random_numbers[idx][i])
        laptime = obj.trajectory_update()
        obj.run_simulation(max_tracking_error=10.0)
        car_on_track = obj.is_trajectory_on_the_track()
        if car_on_track:
            obj.add_visualization_list(car_on_track)
            print("Shifted Laptime: ", laptime, "Car on track: ", car_on_track)

    obj.learning_visualization()
