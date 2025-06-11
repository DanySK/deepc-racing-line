#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
from source.learning_setpoint import LearningSetPoint
from source.universal_setpoint import Universal_SetPoint
from source.learning_universal_setpoint import LearningUniversalSetPoint
from source.learning_genetic import LearningGenetic
import numpy as np
import matplotlib.pyplot as plt
import copy

if __name__ == "__main__":
    # Set numpy random seed for reproducibility
    
    obj = LearningGenetic("IMS")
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
    ### CONSTANTS ####
    ##################

    obj2 = copy.deepcopy(obj)

    obj.genetic_engine(20)
    obj2.monte_carlo_engine(20)

    # Plotting the laptime progress
    fig, ax = plt.subplots()
    obj.plot_laptime_progress(ax, label='Genetic Progress')
    obj2.plot_laptime_progress(ax, label='Monte Carlo Progress')
    fig.savefig("img/laptime_progress.pdf")

