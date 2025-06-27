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
from source.pygens_facade import PyGensFacade
import numpy as np
import matplotlib.pyplot as plt
import copy
import pygad

sys.path.append("DeePC/source")
sys.path.append("source")
import DeePC.source.deepc_tracking as deepc_tracking
import DeePC.source.graph as graph
import DeePC.source.model as model


class Valter_Telemetry(PyGensFacade):

    def run_simulation(self, track_upper_bound=100.0, max_tracking_error=10.0, force_simulation=False):
        """
        Runs a simulation for trajectory tracking using the DEEPC algorithm.
        Parameters:
            track_upper_bound (float, optional): The upper bound for the track. Defaults to 100.0.
            max_tracking_error (float, optional): The maximum allowable tracking error. Defaults to 10.0.
        Attributes:
            self.is_error (bool): Indicates whether an error occurred during the simulation.
            self.simulation_results (object): The results of the trajectory tracking simulation.
        Notes:
            - The simulation uses the DEEPC (Data-Enabled Predictive Control) algorithm.
            - Parameters such as prediction horizon, weighting matrices (Q, R), and regularization terms
                (lambda_g, lambda_y) are predefined within the method.
            - The track file is dynamically generated using the track name and a hash value.
        """                
        N = 100
        parameters = {
            "Q": [1, 1, 1, 100],
            "R": [0.0, 0.0],
            "prediction_horizon": 8,
            "algorithm": "deepc",
            "save_folder": self.output_folder,
            "lambda_g": 10.0 * float(N) / 100.0,
            "lambda_y": [2e2] * 4,
            "N": N,
            "max_tracking_error": max_tracking_error,
            "pacejka_D": 1.6,
            "track": self.track_name+self.hash+".csv",
            "track_upper_bound": track_upper_bound,
        }
        obj = deepc_tracking.DEEPC_Tracking(parameters)
        obj.force_simulation = force_simulation
        self.simulation_results = obj.trajectory_tracking()
        if hasattr(obj, 'result_action'):
            self.simulation_actions = obj.result_action.copy()
        self.rss = obj.rss
        self.is_error = obj.state.is_error()

def fitness_func(ga_instance, solution, solution_idx):
        
        global obj
        for i in range(int(len(solution)/2.0)):
            obj.mutation_timestamp_fixed(i+1, solution[i*2])
            obj.mutation_shift(i+1, solution[i*2+1])

        obj.trajectory_update()
        obj.run_simulation(track_upper_bound = 8.5, max_tracking_error=50.0)
        car_is_on_track = obj.is_trajectory_on_the_track()
        if not car_is_on_track:
            return -1e9  # Return a high penalty if the car is off track
        return -obj.laptime  # Return the laptime as the fitness value

def on_gen(ga_instance):
    print("Generation : ", ga_instance.generations_completed)

def custom_initial_population(pop_size, num_genes):
    """
    Generates a custom initial population for the genetic algorithm.
    Each individual is a vector of length num_genes with values in [0, 1].
    You can modify this function to generate more meaningful initial guesses.
    """
    # Example: Uniform random initialization in [0, 1]
    # Create a default individual: [0.5, 1.0, 0.5, 1.0, ...]
    default_genes = [
        0.79, 0.5,  # Setpoint 1
        0.8, 0.5,   # Setpoint 2
        0.5, 0.5,   # Setpoint 3
        0.65, 0.5,  # Setpoint 4
        1.0, 0.5,   # Setpoint 5
        1.05, 0.5,  # Setpoint 6
        0.9, 0.6,   # Setpoint 7
        1.0, 0.5    # Setpoint 8
    ]
    population = []
    for _ in range(pop_size):
        population.append(default_genes)
    return np.array(population)

def custom_mutation(offspring, ga_instance):
    """
    Custom mutation function for PyGAD.
    Mutates each gene with a certain probability and applies a custom logic.
    """
    global rng_ga
    mutation_range = 0.5  # 20% range to mutate each gene


    for chromosome_idx in range(offspring.shape[0]):
        for gene_idx in range(offspring.shape[1]):
            if gene_idx % 2 == 0:  # Only mutate genes at even indices
                step = rng_ga.uniform(0.0, mutation_range/10.0)
                  # Random step in [-0.1, 0.1]
            else:
                step = rng_ga.uniform(-mutation_range/2.0, mutation_range/2.0)
            offspring[chromosome_idx, gene_idx] += step
            # Clip the value to ensure it stays within [0, 1]
            offspring[chromosome_idx, gene_idx] = np.clip(offspring[chromosome_idx, gene_idx], 0.0, 1.2)
    return offspring

def custom_mutation_one_gene(offspring, ga_instance):
    """
    Custom mutation function for PyGAD.
    Mutates each gene with a certain probability and applies a custom logic.
    """
    global rng_ga
    mutation_range = 0.2  # 20% range to mutate each gene
    
    for chromosome_idx in range(offspring.shape[0]):
        gene_idx = rng_ga.integers(0, offspring.shape[1])  # Randomly select one gene to mutate        
        if gene_idx % 2 == 0:  # Only mutate genes at even indices
            step = rng_ga.uniform(0.0, mutation_range/2.0)
                # Random step in [-0.1, 0.1]
        else:
            step = rng_ga.uniform(-mutation_range, mutation_range)
        offspring[chromosome_idx, gene_idx] += step
        # Clip the value to ensure it stays within [0, 1]
        offspring[chromosome_idx, gene_idx] = np.clip(offspring[chromosome_idx, gene_idx], 0.0, 1.2)
    return offspring

if __name__ == "__main__":
    # Set numpy random seed for reproducibility
    rng_ga = np.random.default_rng(0)
    
    obj = Valter_Telemetry("Silverstone")
    ##################
    ### CONSTANTS ####
    obj.curvature_threshold = 0.005
    obj.minimal_straight_length = 50
    obj.minimal_velocity = 30.0
    obj.initial_velocity = 40.0
    obj.initial_velocity_min = obj.initial_velocity
    obj.timeshare_max = 0.5
    ### CONSTANTS ####
    ##################

    obj.generate_setpoints()
    obj.setpoints.pop(1)
    obj.mutation_shift(2, 0.95, False)
    obj.setpoints.pop(4)
    obj.setpoints.pop(4)
    obj.setpoints.pop(4)
    obj.mutation_shift(3, 0.5, False)
    obj.setpoints.pop(7)
    obj.setpoints.pop(7)
    obj.setpoints.pop(7)
    obj.mutation_shift(6, 0.5, False)
    obj.compute_constant_timestamp()


    # Creating an instance of the GA class inside the ga module. Some parameters are initialized within the constructor.
    gene_space = {'low': 0.0, 'high': 1.2}  # Range for each gene
    num_genes = 16  # Number of genes in the solution
    solution_per_pop = 100  # Number of solutions in the population

    ga_instance = pygad.GA(
        num_generations=100,
        sol_per_pop=solution_per_pop, 
        num_parents_mating=solution_per_pop // 2,  # Number of parents to mate
        fitness_func=fitness_func,        
        gene_space=[gene_space] * num_genes,
        num_genes=num_genes,
        random_seed=0,
        on_generation=on_gen,
        parent_selection_type="rank",   # Selection strategy
        crossover_type="single_point",  # Or "uniform", etc.
        #mutation_type="random",         # Basic mutation
        initial_population=custom_initial_population(solution_per_pop, num_genes),  # Custom initial population
        mutation_type=custom_mutation_one_gene,  # Custom mutation function
        keep_parents=-1,  # Keep the best parent for the next generation
    )

    # Running the GA to optimize the parameters of the function.
    ga_instance.run()
    ga_instance.plot_fitness()

    if True:
        # Getting the best solution and its fitness value.
        solution, solution_fitness, solution_idx = ga_instance.best_solution()
        print("Best solution : ", solution)
        print("Best solution fitness : ", solution_fitness) 
        print("Best solution index : ", solution_idx)


