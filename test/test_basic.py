#!/usr/bin/env python

import pytest
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

source_root = os.path.join(project_root, "source")
if source_root not in sys.path:
    sys.path.insert(0, source_root)

from source.old_trajectory_generation import TrajectoryGeneration
import numpy as np
import os

def test_always_passes():
    assert True

def test_silverstore_9_percent():
    obj = TrajectoryGeneration(
        racetrack="Silverstone",
        curvature_threshold_in=0.005,
        minimal_straight_length_in=50,
        minimal_velocity_in=30.0,
        initial_velocity_in=30.0,
        time_mutation_step_in=0.5,
        position_mutation_step_in=0.5,
        memory_efficient_in=True,  # Enable memory-efficient mode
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

    for i in range(int(len(solution)//2)):
        obj.mutation_timestamp_fixed(i+1, solution[i*2])
        obj.mutation_shift_fixed(i+1, solution[i*2+1])

    obj.trajectory_update()

    result = obj.run_simulation({"track_upper_bound": 8.5, "max_tracking_error": 10.0})
    if result < 0.0:
        print("Out of the track.")

def test_silverstone_steering_spike():
    obj = TrajectoryGeneration(
        racetrack="Silverstone",
        curvature_threshold_in=0.005,
        minimal_straight_length_in=50,
        minimal_velocity_in=30.0,
        initial_velocity_in=30.0,
        time_mutation_step_in=0.5,
        position_mutation_step_in=0.5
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

    solution = [0.7, 0.5, 
                0.5, 0.5, 
                0.5, 0.5,
                0.5, 0.5, 
                0.0, 0.5, 
                0.0, 0.5,
                0.0, 0.5, 
                0.0, 0.5]

    for i in range(int(len(solution)//2)):
        obj.mutation_timestamp_fixed(i+1, solution[i*2])
        obj.mutation_shift_fixed(i+1, solution[i*2+1])

    obj.trajectory_update()

    result = obj.run_simulation({"track_upper_bound": 4.0, "max_tracking_error": 50.0, "force_simulation": True})
    if result < 0.0:
        print("Out of the track.")
        
    steering_list = [res.steering for res in obj.simulation_actions]
    if any(abs(val) > 0.05 for val in steering_list):
        assert False, "Steering value exceeds 0.05 radians."

def test_advance_timestamp():
    obj = TrajectoryGeneration(
        racetrack="Silverstone",
        curvature_threshold_in=0.005,
        minimal_straight_length_in=50,
        minimal_velocity_in=30.0,
        initial_velocity_in=40.0,
        time_mutation_step_in=0.5,
        position_mutation_step_in=0.5,
        memory_efficient_in=True,  # Enable memory-efficient mode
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
    parameters_in = {
        "track_upper_bound": 8.5, 
        "max_tracking_error": 50.0, 
        "N": 100,
        "lambda_g": 10.0 * float(100) / 100.0,
        "prediction_horizon": 8,
    }

    # Run the simulation before computing advance timestamp
    obj.trajectory_update()
    result_before = obj.run_simulation(parameters_in)
    if result_before < 0.0:
        assert False, "Out of the track."

    # Compute advance timestamp for one setpoints
    obj.compute_advance_timestamp(parameters_in, up_to_setpoint=2)

    # Run the simulation after computing advance timestamp
    obj.trajectory_update()
    result_after = obj.run_simulation(parameters_in)

    # Check if the result after computing advance timestamp is valid
    if result_after < 0.0:
        assert False, "Out of the track."
    
    # Ensure that the result after is better than before
    if result_after >= result_before:
        assert False, "Advance timestamp did not improve the result."
