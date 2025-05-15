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





    for k in range(2):
        alpha = 0.05
        car_on_track = True
        while car_on_track:
            obj.initial_velocity *= 1.0+alpha
            print("Initial velocity: ", obj.initial_velocity)
            obj.trajectory_update()
            obj.run_simulation(max_tracking_error=100.0)
            car_on_track = obj.is_trajectory_on_the_track()
        obj.initial_velocity /= 1.0+alpha

        print("Initial velocity: ", obj.initial_velocity)
        
        
        for each in obj.setpoints:
            car_on_track = True
            if each.max_timestamp == 0.0:
                continue
            while car_on_track:
                each.timestamp *= 1.0-alpha
                obj.trajectory_update()
                obj.run_simulation(max_tracking_error=100.0)
                car_on_track = obj.is_trajectory_on_the_track()
            each.timestamp /= 1.0-alpha
            print("From max timestamp: ", each.max_timestamp, "to: ", each.timestamp)
        print("Default RSS: ", obj.rss)
        default_rss = obj.rss

        if k == 0:
            obj.add_visualization_list(True)

        for each in obj.setpoints:
            if each.max_timestamp == 0.0 or each.description == "Speed" or each.description == "Brake":
                continue
            car_on_track = True
            value = 3.0

            # Plot shift vs RSS
            shift_dict = {}
            for i in range(20):
                value = i-10.0
                each.set_shift(value)
                obj.trajectory_update()
                obj.run_simulation(max_tracking_error=100.0)
                car_on_track = obj.is_trajectory_on_the_track()
                if car_on_track:
                    shift_dict[value] = obj.rss
            # Find the shift with the lowest RSS
            shift = min(shift_dict, key=shift_dict.get)
            each.set_shift(shift)
            obj.trajectory_update()
            obj.run_simulation(max_tracking_error=100.0)
            car_on_track = obj.is_trajectory_on_the_track()
            print("Shift: ", shift, "RSS: ", shift_dict[shift], "Car on track: ", car_on_track)
        obj.add_visualization_list(True)

    
    obj.learning_visualization()
    exit()

