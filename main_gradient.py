#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
from source.learning_setpoint import LearningSetPoint
import numpy as np

if __name__ == "__main__":

    obj = LearningSetPoint("IMS")



    ##################
    ### CONSTANTS ####
    obj.curvature_threshold = 0.001
    obj.minimal_straight_length = 100
    obj.minimal_velocity = 50.0
    obj.initial_velocity = 50.0

    # Gradient Descent 
    step = 1.1
    alpha = 0.1
    ### CONSTANTS ####
    ##################


    # Gradient computation
    vector = obj.velocity_optimization_vector()
    last_laptime = obj.trajectory_update()
    gradient = []
    
    for idx, each in enumerate(vector):
        local_vector = vector.copy()
        local_vector[idx] = each * step
        laptime = obj.trajectory_update(local_vector)
        gradient.append((laptime - last_laptime) / ((step-1) * each))
    
    print("Gradient: ", gradient)
    car_on_track = True
    while car_on_track:
        vector = np.array(vector) - (np.array(gradient) * alpha)
        obj.trajectory_update(vector)
        obj.run_simulation(max_tracking_error=9999.0)
        car_on_track = obj.is_trajectory_on_the_track()
        obj.add_visualization_list(car_on_track)
    obj.learning_visualization()
