#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.velocity_generation import VelocityGeneration
import numpy as np
import pygad

parameters_in = {
        "track_upper_bound": 100.0, 
        "max_tracking_error": 50.0, 
        "N": 100,
        "lambda_g": 10.0 * float(100) / 100.0,
        "prediction_horizon": 8,
    }

def fitness_func(ga_instance, solution, solution_idx):
        
    global obj
    obj.mutatuion(solution, 0)
    value = obj.trajectory_generate(parameters_in, 0)
    return value

def custom_initial_population(pop_size, num_genes):
    """
    Generates a custom initial population for the genetic algorithm.
    Each individual is a vector of length num_genes with values in [0, 1].
    You can modify this function to generate more meaningful initial guesses.
    """
    # Example: Uniform random initialization in [0, 1]
    # Create a default individual: [0.5, 1.0, 0.5, 1.0, ...]
    default_genes = [
        0.5, 0.5,   # Setpoint 1
        0.5, 0.5,   # Setpoint 2
        0.5, 0.5,   # Setpoint 3
        0.5, 0.5,   # Setpoint 4
        0.5, 0.5,   # Setpoint 5
        0.5, 0.5,   # Setpoint 6
        0.5, 0.5,   # Setpoint 7
        0.5, 0.5    # Setpoint 8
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
    mutation_range = 0.3  # 20% range to mutate each gene
    how_many_genes = offspring.shape[1] // 3  # Number of genes to mutate

    selector = rng_ga.integers(0, offspring.shape[1], size=how_many_genes)

    for chromosome_idx in range(offspring.shape[1]):
        for gene_idx in selector:
            value = offspring[chromosome_idx, gene_idx]
            new_value = 10.0 # Very big number
            while abs(new_value - value) > mutation_range:
                # Generate a new value within the mutation range
                new_value = rng_ga.uniform(0.0, 1.0)
            offspring[chromosome_idx, gene_idx] = new_value
    return offspring


if __name__ == "__main__":
    # Set numpy random seed for reproducibility
    rng_ga = np.random.default_rng(0)
    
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
    for i in range(len(obj.setpoints[0])):
        value = obj.setpoints[0][i].get_velocity()
        print(f"Setpoint {i} velocity: {value}")
    exit()

    # Creating an instance of the GA class inside the ga module. 
    # Some parameters are initialized within the constructor.
    gene_space = {'low': 0.0, 'high': 1.0}  # Range for each gene
    num_genes = 16  # Number of genes in the solution
    solution_per_pop = 100  # Number of solutions in the population

    ga_instance = pygad.GA(
        num_generations=10,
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
        mutation_type=custom_mutation,  # Custom mutation function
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
