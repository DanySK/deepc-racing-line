#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.trajectory_generation import TrajectoryGeneration
import numpy as np
import pygad

def fitness_func(ga_instance, solution, solution_idx):
        
        global obj
        for i in range(int(len(solution)/2.0)):
            obj.mutation_timestamp_fixed(i+1, solution[i*2])
            obj.mutation_shift_fixed(i+1, solution[i*2+1])

        obj.trajectory_update()
        return obj.run_simulation({"track_upper_bound": 8.5})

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
    obj.compute_advance_timestamp(parameters_in, up_to_setpoint=2)  # Compute advance timestamp for all setpoints
    exit()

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


