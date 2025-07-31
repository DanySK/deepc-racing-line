#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.old_velocity_generation import VelocityGeneration
import numpy as np
import matplotlib.pyplot as plt

N = 100
parameters_in = {
        "track_upper_bound": 100.0, 
        "max_tracking_error": 50.0, 
        "N": N,
        "lambda_g": 10.0 * float(N) / 100.0,
        "prediction_horizon": 8,
        "Q": [1, 1, 1, 100],
        "R": [0.0, 0.0],
        "lambda_g": 10.0 * float(N) / 100.0,
        "lambda_y": [2e2, 2e2, 2e2, 2e2],
    }

if __name__ == "__main__":
    
    obj = VelocityGeneration(
        racetrack="Silverstone",
        curvature_threshold_in=0.005,
        minimal_straight_length_in=50,
        minimal_velocity_in=30.0,
        initial_velocity_in=30.0,
        memory_efficient_in= True,  # Set to True for memory efficiency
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
    obj.setpoints = [element[:9] for element in obj.setpoints]
    obj.pre_computation_velocity(9, parameters_in)

    solution = [
        0.98576964, 
        0.68228289,
        0.31968164,
        0.12275688,
        0.48067774,
        0.49419921,
        0.52133078,
        0.20798635
    ]
    obj.mutatuion_path(solution, 0)

    obj.telemetry_generation(parameters_in=parameters_in)
    

    