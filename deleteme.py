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
            obj.mutation_shift(i+1, solution[i*2])
            obj.mutation_timestamp_fixed(i+1, solution[i*2 + 1])

        obj.trajectory_update()
        obj.run_simulation(track_upper_bound = 12.0, max_tracking_error=50.0)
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
    default_genes = [0.5 if i % 2 == 0 else 0.0 for i in range(num_genes)]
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
    mutation_range = 0.1  # 20% range to mutate each gene
    for chromosome_idx in range(offspring.shape[0]):
        for gene_idx in range(offspring.shape[1]):
            if only_velocity:
                step = rng_ga.uniform(0.0, mutation_range)
            else:
                if gene_idx % 2 == 0:  # Only mutate genes at even indices
                    step = rng_ga.uniform(-mutation_range/2.0, mutation_range/2.0)  # Random step in [-0.1, 0.1]
                else:
                    step = rng_ga.uniform(0.0, mutation_range)
            offspring[chromosome_idx, gene_idx] += step
            # Clip the value to ensure it stays within [0, 1]
            offspring[chromosome_idx, gene_idx] = np.clip(offspring[chromosome_idx, gene_idx], 0.0, 1.0)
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

    #solution = [
    #    0.79, 0.5,  # Setpoint 1
    #    0.8, 0.5,   # Setpoint 2
    #    0.5, 0.5,   # Setpoint 3
    #    0.65, 0.5,  # Setpoint 4
    #    1.0, 0.5,   # Setpoint 5
    #    1.05, 0.5,  # Setpoint 6
    #    0.9, 0.6,   # Setpoint 7
    #    1.0, 0.5    # Setpoint 8
    #]

    #solution = [
    #    0.91077726, 0.23463063, 
    #    0.88604491, 0.4677395, 
    #    0.55507295, 0.62265081,
    #    0.75720425, 0.97768084, 
    #    1.08292983, 0.6758445, 
    #    1.14553078, 0.0,
    #    0.95818175, 0.70042325, 
    #    1.01601571, 1.16972991
    #]

    solution = [0.79, 0.5, 
                0.87253639, 0.5, 
                0.5, 0.6342392,
                0.6938305, 0.5, 
                1.2, 0.5, 
                1.05, 0.5733064,
                0.93999759, 0.6974363, 
                1.17755169, 0.67114257]


    for i in range(int(len(solution)//2)):
        obj.mutation_timestamp_fixed(i+1, solution[i*2])
        obj.mutation_shift(i+1, solution[i*2 + 1])

    obj.trajectory_update()
    if False:
        obj.plot_path()
        exit()

    obj.run_simulation(track_upper_bound = 8.5, max_tracking_error=50.0, force_simulation=True)
    car_is_on_track = obj.is_trajectory_on_the_track()
    if not car_is_on_track:
        print("Out of the track.")
    obj.add_visualization_list(True)
    obj.learning_visualization()

    velocity_list = [res.speed for res in obj.simulation_results]
    steering_list = [res.steering for res in obj.simulation_actions]
    throttle_list = [res.throttle if res.throttle > 0 else 0 for res in obj.simulation_actions]
    brake_list = [-res.throttle if res.throttle < 0 else 0 for res in obj.simulation_actions]
    time = np.arange(len(velocity_list)) / 100.0  # 100Hz sampling

    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axs[0].plot(time, velocity_list, label='Velocity')
    axs[0].set_ylabel('Velocity [m/s]')
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(time, steering_list, label='Steering', color='orange')
    axs[1].set_ylabel('Steering [rad]')
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(time, throttle_list, label='Throttle', color='green')
    axs[2].set_ylabel('Throttle')
    axs[2].legend()
    axs[2].grid(True)

    axs[3].plot(time, brake_list, label='Brake', color='red')
    axs[3].set_ylabel('Brake')
    axs[3].set_xlabel('Time [s]')
    axs[3].legend()
    axs[3].grid(True)

    plt.tight_layout()
    plt.show()

