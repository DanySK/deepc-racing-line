#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.trajectory_generation import TrajectoryGeneration
import numpy as np
import matplotlib.pyplot as plt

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
    
    obj = TrajectoryGeneration(
        racetrack="Silverstone",
        curvature_threshold_in=0.005,
        minimal_straight_length_in=50,
        minimal_velocity_in=30.0,
        initial_velocity_in=40.0,
        time_mutation_step_in=0.5,
        position_mutation_step_in=0.5,
        )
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

    obj.run_simulation({"track_upper_bound": 8.5, "max_tracking_error": 50.0, "force_simulation": True})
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

