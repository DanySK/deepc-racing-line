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
from source.learning_genetic import LearningGenetic
from source.pygens_facade import PyGensFacade
import numpy as np
import matplotlib.pyplot as plt
import copy
import pygad

if __name__ == "__main__":
    print("Hello world from PyGAD!")

    obj = PyGensFacade("IMS")
    ##################
    ### CONSTANTS ####
    obj.curvature_threshold = 0.001
    obj.minimal_straight_length = 100
    obj.minimal_velocity = 50.0
    obj.initial_velocity = 50.0
    obj.initial_velocity_min = obj.initial_velocity
    obj.timeshare_max = 0.1
    ### CONSTANTS ####
    ##################

    obj.generate_setpoints()

    def fitness_func(ga_instance, solution, solution_idx):
        
        global obj

        obj.generate_setpoints()
        obj.set_pygad_solution(solution)        
        obj.trajectory_update()
        obj.run_simulation(max_tracking_error=50.0)
        car_is_on_track = obj.is_trajectory_on_the_track()
        if not car_is_on_track:
            return -1000.0  # Return a high penalty if the car is off track
        return -obj.laptime  # Return the laptime as the fitness value

    # Creating an instance of the GA class inside the ga module. Some parameters are initialized within the constructor.
    ga_instance = pygad.GA(
        num_generations=100,
        num_parents_mating=5, 
        fitness_func=fitness_func,
        sol_per_pop=10, 
        gene_space={
            "low": 0.0,
            "high": 1.0
        },
        num_genes=len(obj.setpoints) * 2,
        random_seed=0,)

    # Running the GA to optimize the parameters of the function.
    ga_instance.run()
    ga_instance.plot_fitness()

    # Getting the best solution.
    solution, solution_fitness, solution_idx = ga_instance.best_solution()
    print(f"Best solution : {solution}")
    print(f"Best laptime : {solution_fitness}")
    print(f"Best solution index : {solution_idx}")
    print("End of PyGAD example.")

    