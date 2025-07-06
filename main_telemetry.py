#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.velocity_generation import VelocityGeneration
import numpy as np
import matplotlib.pyplot as plt

parameters_in = {
        "track_upper_bound": 100.0, 
        "max_tracking_error": 50.0, 
        "N": 100,
        "lambda_g": 10.0 * float(100) / 100.0,
        "prediction_horizon": 8,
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
    obj.pre_computation_velocity(8, parameters_in)

    solution = [
        0.48400109,
        0.54758911,
        0.47589581,
        0.46827596,
        0.51989637,
        0.44729622,
        0.53690519,
        0.46244323,
        0.3997809,
        0.51629777,
        0.52296351,
        0.50541563,
        0.51086575,
        0.60710781,
        0.47044337,
        0.49551292
    ]

    obj.telemetry_generation()
    

    