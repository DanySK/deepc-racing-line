#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
from source.learning_setpoint import LearningSetPoint
from source.universal_setpoint import Universal_SetPoint
from source.learning_universal_setpoint import LearningUniversalSetPoint
from source.learning_metagenetic import LearningMetaGenetic
import numpy as np
import matplotlib.pyplot as plt
import copy

if __name__ == "__main__":
    # Set numpy random seed for reproducibility
    
    obj = LearningMetaGenetic("Silverstone")
    ##################
    ### CONSTANTS ####
    obj.curvature_threshold = 0.005
    obj.minimal_straight_length = 100
    obj.minimal_velocity = 10.0
    obj.initial_velocity = 10.0
    obj.timeshare_max = 0.2
    obj.population_size = 10
    obj.recombination_probability = 0.8
    obj.mutation_probability = 0.5
    obj.metawindow = 200
    ### CONSTANTS ####
    ##################

    obj.generate_setpoints()
    obj.mutation_shift(1, 0.95, False)
    obj.mutation_shift(17, 0.4, False)
    obj.mutation_shift(24, 0.7, False)
    obj.mutation_shift(27, 0.5, False)
    obj.mutation_shift(29, 0.4, False)
    obj.mutation_shift(30, 0.8, False)
    obj.mutation_shift(38, 0.1, False)
    obj.mutation_shift(39, 0.9, False)
    obj.mutation_shift(45, 0.8, False)
    obj.mutation_shift(42, 0.8, False)
    obj.setpoints.pop(3)
    obj.setpoints.pop(4)
    obj.setpoints.pop(6)
    obj.setpoints.pop(6)
    obj.setpoints.pop(7)
    obj.setpoints.pop(26)
    obj.setpoints.pop(28)
    obj.setpoints.pop(28)
    obj.setpoints.pop(29)
    obj.setpoints.pop(32)
    obj.setpoints.pop(39)
    obj.setpoints.pop(37)
    obj.setpoints.pop(47)
    obj.setpoints.pop(47)
    obj.setpoints.pop(48)
    obj.setpoints.pop(56)
    obj.custom_population()
    obj.metacarlo_engine(150)

    # Plot the results
    fig, ax = plt.subplots()
    obj.plot_laptime_progress(ax, label='Meta Carlo')
    fig.savefig("img/silverstone_laptime_progress.pdf")

    # Animation of the best trajectory
    if False:
        #obj3.load_trajectory_from_population(0)
        #obj3.trajectory_update()
        #obj3.run_simulation(max_tracking_error=50.0)
        #obj3.add_visualization_list(True)
        obj3.learning_visualization()

