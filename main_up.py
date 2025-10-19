#!/usr/bin/env python

import source.reference_trajectory as reference_trajectory
import source.racetrack as racetrack
import source.setpoint as setpoint
import source.control_algorithm as control_algorithm  
import source.gene_space as gene_space
import source.population as population
import source.optimization as optimization
import numpy as np
import pygad

def fitness_func(ga_instance, solution, solution_idx):
    global racetrack_obj
    global reference_trajectory
    global control_algorithm
    # Restore SetPoint objects from flat array
    setpoints = []
    for idx in range(int(len(solution)/3)):
        value1 = solution[3*idx]
        value2 = solution[3*idx + 1]
        value3 = solution[3*idx + 2]
        if value1 is None or np.isnan(value1) or value2 is None or np.isnan(value2) or value3 is None or np.isnan(value3):
            continue
        sp = setpoint.SetPoint(
            distance_from_start_in=value1,
            lateral_distance_in=value2,
            velocity_in=value3
        )
        setpoints.append(sp)
    reference_trajectory_obj = reference_trajectory.ReferenceTrajectory(
        track_in=racetrack_obj,
        setpoints_in=setpoints
    )
    reference_points = reference_trajectory_obj.to_reference_points(100)
    file_name = reference_trajectory_obj.to_file(reference_points, track_name, "results")
    run_result = control_algorithm.run_on_trajectory(file_name)
    is_on_track = racetrack_obj.check_track_boundaries(run_result)
    if not is_on_track:
        return 1e6  # Large penalty for going off track
    return run_result.lap_time

def custom_initial_population(pop_size, num_genes):  
    global racetrack_obj  
    setpoints = racetrack_obj.to_initial_setpoints(
        minimal_velocity=10.0,
        curvature_threshold=0.001,
        minimal_straight_length=50.0,
        number_of_setpoints_per_turn=10,
        max_orthogonal_shift=5.0,
        always_central=True
    )
    initial_solution = [item for sp in setpoints for item in sp.as_array()]
    population = [initial_solution for _ in range(pop_size)]
    return population

def custom_mutation(offspring, ga_instance):
    global gene_space
    global setpoint
    global rng
    mutated_offspring = []
    for each_individual in offspring:
        setpoints = []
        for idx in range(int(len(each_individual)/3)):
            setpoint_obj = setpoint.SetPoint(
                distance_from_start_in=each_individual[3*idx],
                lateral_distance_in=each_individual[3*idx + 1],
                velocity_in=each_individual[3*idx + 2]
            )
            mutated_sp = gene_space.mutate(setpoint_obj, rng)
            setpoints.append(mutated_sp)
        mutated_individual = [item for sp in setpoints for item in sp.as_array()]
        mutated_offspring.append(mutated_individual)
    return np.array(mutated_offspring)

def custom_crossover(parents, offspring_size, ga_instance):
    global setpoint
    global up_optimization_instance
    global racetrack_obj
    global rng

    # Restore SetPoint objects from flat arrays
    setpoints_individuals = []
    for each_individual in parents:
        setpoints = []
        for idx in range(int(len(each_individual)/3)):
            setpoint_obj = setpoint.SetPoint(
                distance_from_start_in=each_individual[3*idx],
                lateral_distance_in=each_individual[3*idx + 1],
                velocity_in=each_individual[3*idx + 2]
            )
            setpoints.append(setpoint_obj)
        setpoints_individuals.append(setpoints)

    # Split individuals into microsectors
    microsector_start = 0.0
    microsector_end = up_optimization_instance.section_length
    microsectors_list = []
    while microsector_start < racetrack_obj.track_length:
        individuals_list = []
        for every_individual in setpoints_individuals:
            microsector = []
            for every_setpoint in every_individual:
                if every_setpoint.distance_from_start > microsector_end:
                    break
                if every_setpoint.distance_from_start >= microsector_start:
                    microsector.append(every_setpoint)
            individuals_list.append(microsector)
        microsectors_list.append(individuals_list)
        microsector_start += up_optimization_instance.section_length
        microsector_end += up_optimization_instance.section_length

    # Shuffle microsectors
    crossovered = []
    for _ in range(offspring_size[0]):
        new_individual = []
        for every_microsector in microsectors_list:
            if every_microsector:
                selected = every_microsector[rng.integers(0, len(every_microsector))]
                new_individual.extend(selected)
        crossovered.append(new_individual)

    # Present crossovered individuals as list values
    resulting_individuals = []
    for each_individual in crossovered:
        individual = [item for sp in each_individual for item in sp.as_array()]
        if len(individual) < offspring_size[1]:
            # Pad with last setpoint if needed
            last_sp = setpoint.SetPoint(
                distance_from_start_in=None,
                lateral_distance_in=None,
                velocity_in=None
            )
            while len(individual) < offspring_size[1]:
                individual.extend(last_sp.as_array())
        resulting_individuals.append(individual)

    return np.array(resulting_individuals)

if __name__ == "__main__":

    rng = np.random.default_rng(1)

    track_name = "Silverstone"  # Example track name

    racetrack_obj = racetrack.Track(track_name)

    velocity_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=200.0
    )

    distance_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=racetrack_obj.track_length,
    )

    lateral_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=racetrack_obj.max_lateral_distance, 
        min_value=-racetrack_obj.max_lateral_distance
    )

    gene_space = gene_space.GeneSpace(
        velocity_nucleus=velocity_nucleus,
        distance_nucleus=distance_nucleus,
        lateral_nucleus=lateral_nucleus
    )

    setpoints = racetrack_obj.to_initial_setpoints(
        minimal_velocity=10.0,
        curvature_threshold=0.001,
        minimal_straight_length=50.0,
        number_of_setpoints_per_turn=10,
        max_orthogonal_shift=5.0,
        always_central=True
    )

    up_optimization_instance = optimization.Optimization(
        distance_to_collapse_in=0.1,
        genome_size_in=len(setpoints),
        section_length_in=10.0,
        population_in=population.Population(population_size_in=4, mating_pool_size_in=2),
        gene_space_in=gene_space
    )

    optimization.singleton = up_optimization_instance
    control_algorithm = control_algorithm.ControlAlgorithm()
    solution_per_pop = up_optimization_instance.population.population_size  # Number of solutions in the population
    num_genes = up_optimization_instance.genome_size  # Number of genes in each solution
    solution_space = gene_space.as_range() * num_genes

    ga_instance = pygad.GA(
        num_generations=2,
        sol_per_pop=solution_per_pop, 
        num_parents_mating=solution_per_pop // 2,  # Number of parents to mate
        fitness_func=fitness_func,        
        gene_space=solution_space,
        num_genes=num_genes,
        random_seed=0,
        #on_generation=on_generation,
        parent_selection_type="sss",   # Selection strategy
        #crossover_type="single_point",  # Or "uniform", etc.
        initial_population=custom_initial_population(solution_per_pop, num_genes),  # Custom initial population
        mutation_type=custom_mutation,  # Custom mutation function
        crossover_type=custom_crossover,  # Custom crossover function
        keep_parents=-1,  # Keep the best parent for the next generation
        keep_elitism=0,  # No elitism in this case
    )

    ga_instance.run()