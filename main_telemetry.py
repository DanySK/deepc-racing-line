#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.velocity_generation import VelocityGeneration
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    
    obj = VelocityGeneration(
        racetrack="Silverstone",
        curvature_threshold_in=0.005,
        minimal_straight_length_in=50,
        minimal_velocity_in=30.0,
        initial_velocity_in=30.0,
        time_mutation_step_in=0.5,
        position_mutation_step_in=0.5,
        )

    obj.generate_setpoints()
    [element.pop(1) for element in obj.setpoints]
    [element[2].set_distance_from_start(380.0) for element in obj.setpoints]
    [element.pop(4) for element in obj.setpoints]
    [element.pop(4) for element in obj.setpoints]
    [element.pop(4) for element in obj.setpoints]
    [element[3].set_distance_from_start(415.0) for element in obj.setpoints]
    [element.pop(7) for element in obj.setpoints]
    [element.pop(7) for element in obj.setpoints]
    [element.pop(7) for element in obj.setpoints]
    [element[6].set_distance_from_start(625.0) for element in obj.setpoints]

    solution = [0.8, 0.5, 
                0.5, 0.5, 
                0.5, 0.5,
                0.5, 0.5, 
                0.0, 0.5, 
                0.0, 0.5,
                0.0, 0.5, 
                0.0, 0.5]

    obj.telemetry_generation({"track_upper_bound": 6.0})
    

    