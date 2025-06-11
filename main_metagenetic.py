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
    
    obj = LearningMetaGenetic("IMS")
    ##################
    ### CONSTANTS ####
    obj.curvature_threshold = 0.001
    obj.minimal_straight_length = 100
    obj.minimal_velocity = 50.0
    obj.initial_velocity = 50.0
    obj.timeshare_max = 0.2
    obj.population_size = 10
    obj.recombination_probability = 0.8
    obj.mutation_probability = 0.5
    obj.metawindow = 50
    ### CONSTANTS ####
    ##################

    obj2 = copy.deepcopy(obj)
    obj3 = copy.deepcopy(obj)
    obj4 = copy.deepcopy(obj)

    obj.metagenetic_engine(200)
    obj2.genetic_engine(200)
    obj3.metacarlo_engine(200)
    obj4.monte_carlo_engine(200)

    # Plot the results
    fig, ax = plt.subplots()
    obj.plot_laptime_progress(ax, label='Meta Genetic')
    obj2.plot_laptime_progress(ax, label='Genetic')
    obj3.plot_laptime_progress(ax, label='Meta Carlo')
    obj4.plot_laptime_progress(ax, label='Monte Carlo')
    fig.savefig("img/metagenetic_laptime_progress.pdf")

    # Animation of the best trajectory
    if True:
        #obj3.load_trajectory_from_population(0)
        #obj3.trajectory_update()
        #obj3.run_simulation(max_tracking_error=50.0)
        #obj3.add_visualization_list(True)
        obj3.learning_visualization()

