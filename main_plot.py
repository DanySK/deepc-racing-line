#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.old_velocity_generation import VelocityGeneration
import numpy as np
import pygad
import matplotlib.pyplot as plt

N = 100
parameters_in = {
        "track_upper_bound": 100.0, 
        "max_tracking_error": 50.0, 
        "N": N,
        "lambda_g": 10.0 * float(N) / 100.0,
        "prediction_horizon": 8,
    }

def fitness_func(ga_instance, solution, solution_idx):
        
    global obj
    obj.mutatuion_path(solution, 0)
    result = obj.trajectory_generate(parameters_in, 0)
    returnable = np.array([-result[0], -result[1]])
    return -result[1]

def custom_initial_population(pop_size, num_genes):
    """
    Generates a custom initial population for the genetic algorithm.
    Each individual is a vector of length num_genes with values in [0, 1].
    You can modify this function to generate more meaningful initial guesses.
    """
    # Example: Uniform random initialization in [0, 1]
    # Create a default individual: [0.5, 1.0, 0.5, 1.0, ...]
    default_genes = [0.5] * num_genes  # Initialize with 0.5 for all genes
    population = []
    for _ in range(pop_size):
        population.append(default_genes)
    return np.array(population)

def restore_initial_population(pop_size, individual):
    """
    Restores the initial population to its default state.
    This is useful if you want to reset the population during the GA run.
    """
    population = []
    for _ in range(pop_size):
        population.append(individual)
    return np.array(population)

def custom_mutation(offspring, ga_instance):
    """
    Custom mutation function for PyGAD.
    Mutates each gene with a certain probability and applies a custom logic.
    """
    global rng_ga
    mutation_range = 0.2  # 100% range to mutate each gene
    how_many_genes = 1 #offspring.shape[1] // 3  # Number of genes to mutate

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

def on_generation(ga_instance):

    print("Generation = {generation}".format(generation=ga_instance.generations_completed))
    #print("Fitness of population : ", ga_instance.last_generation_fitness)
    print("Best individual: ", np.max(ga_instance.last_generation_fitness))


if __name__ == "__main__":
    
    x_list = [1, 2, 3, 4, 5, 6, 7, 9, 10, 15, 20]
    y_list = []

    plt.figure(figsize=(8, 5))
        
    for index, i_error in enumerate(x_list):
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
        obj.output_folder += "_plot_"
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


        obj.pre_computation_velocity(9, parameters_in, error_threshold = i_error, step = 10.0)
        obj.pre_computation_velocity(9, parameters_in, error_threshold = i_error, step = 5.0)
        obj.pre_computation_velocity(9, parameters_in, error_threshold = i_error, step = 1.0)

        gene_space = {'low': 0.0, 'high': 1.0}  # Range for each gene
        num_genes = 8  # Number of genes in the solution
        solution_per_pop = 50  # Number of solutions in the population

        ga_instance = pygad.GA(
            num_generations=50,
            sol_per_pop=solution_per_pop, 
            num_parents_mating=solution_per_pop // 2,  # Number of parents to mate
            fitness_func=fitness_func,        
            gene_space=[gene_space] * num_genes,
            num_genes=num_genes,
            random_seed=0,
            on_generation=on_generation,
            parent_selection_type="sss",   # Selection strategy
            crossover_type="single_point",  # Or "uniform", etc.
            initial_population=custom_initial_population(solution_per_pop, num_genes),  # Custom initial population
            mutation_type=custom_mutation,  # Custom mutation function
            keep_parents=-1,  # Keep the best parent for the next generation
            keep_elitism=0,  # No elitism in this case
        )

        ga_instance.run()

        plt.plot(np.array(ga_instance.best_solutions_fitness)/i_error, color=plt.cm.viridis(index/len(x_list)), label=f'Error: {i_error}')

        # Getting the best solution and its fitness value.
        solution, solution_fitness, solution_idx = ga_instance.best_solution(pop_fitness=ga_instance.last_generation_fitness)
        print("Best solution : ", solution)
        print("Best solution fitness : ", solution_fitness) 
        print("Best solution index : ", solution_idx)
        
        y_list.append((i_error + solution_fitness))

    plt.legend()
    plt.xlabel('Populations')
    plt.ylabel('Tracking error')
    plt.title('Optimization progress for different error thresholds')
    plt.grid(True)
    plt.savefig("img/progress_genetic.pdf")
    

    plt.figure(figsize=(8, 5))
    plt.xscale('log')
    plt.plot(x_list, y_list, color='b', label='Error Progress')
    plt.legend()
    plt.xlabel('Tracking error threshold')
    plt.ylabel('Solution Progress')
    plt.title('Solution Progress vs Error Threshold')
    plt.grid(True)
    plt.savefig("img/progress.pdf")
        