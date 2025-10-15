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
    global racetrack
    global reference_trajectory
    global control_algorithm
    # Restore SetPoint objects from flat array
    setpoints = []
    for idx in range(int(len(solution)/3)):
        sp = setpoint.SetPoint(
            distance_from_start_in=solution[3*idx],
            lateral_distance_in=solution[3*idx + 1],
            velocity_in=solution[3*idx + 2]
        )
        setpoints.append(sp)
    reference_trajectory_obj = reference_trajectory.ReferenceTrajectory(
        track_in=racetrack,
        setpoints_in=setpoints
    )
    reference_points = reference_trajectory_obj.to_reference_points(100)
    file_name = reference_trajectory_obj.to_file(reference_points, track_name, "results")
    run_result = control_algorithm.run_on_trajectory(file_name)
    is_on_track = racetrack.check_track_boundaries(run_result)
    if not is_on_track:
        return 1e6  # Large penalty for going off track
    return run_result.lap_time

def custom_initial_population(pop_size, num_genes):  
    global racetrack  
    setpoints = racetrack.to_initial_setpoints(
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
    # Transpose list of lists 
    transposed = list(map(list, zip(*setpoints_individuals)))
    crossover = []
    for each in transposed:
        setpoint_obj = setpoint.SetPoint(0.0, 0.0, 0.0)
        # Average the SetPoint attributes
        for each_setpoint in each:
            setpoint_obj.distance_from_start += each_setpoint.distance_from_start
            setpoint_obj.lateral_distance += each_setpoint.lateral_distance
            setpoint_obj.velocity += each_setpoint.velocity
        setpoint_obj.distance_from_start /= len(each)
        setpoint_obj.lateral_distance /= len(each)
        setpoint_obj.velocity /= len(each)
        crossover.append(setpoint_obj.as_array())
    merged = [item for sublist in crossover for item in sublist]
    merged = [merged for _ in range(offspring_size[0])]
    return np.array(merged)

if __name__ == "__main__":

    rng = np.random.default_rng(1)

    track_name = "Silverstone"  # Example track name

    racetrack = racetrack.Track(track_name)

    velocity_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=200.0
    )

    distance_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=racetrack.track_length,
    )

    lateral_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=racetrack.max_lateral_distance, 
        min_value=-racetrack.max_lateral_distance
    )

    gene_space = gene_space.GeneSpace(
        velocity_nucleus=velocity_nucleus,
        distance_nucleus=distance_nucleus,
        lateral_nucleus=lateral_nucleus
    )

    setpoints = racetrack.to_initial_setpoints(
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
        section_length_in=1.0,
        population_in=population.Population(population_size_in=4, mating_pool_size_in=2),
        gene_space_in=gene_space
    )



    import source.optimization as optimization
#
    optimization.singleton = up_optimization_instance
#
    #reference_trajectory = reference_trajectory.ReferenceTrajectory(racetrack, setpoints)
#
    #reference_points = reference_trajectory.to_reference_points(100)
    #reference_trajectory.plot_reference_trajectory(reference_points)
    #file_name = reference_trajectory.to_file(reference_points, track_name, "results")
    control_algorithm = control_algorithm.ControlAlgorithm()
    #run_result = control_algorithm.run_on_trajectory(file_name)
    #print(run_result)
    #is_on_track = racetrack.check_track_boundaries(run_result)
    #print(f"Is the trajectory on the track? {'Yes' if is_on_track else 'No'}")

    solution_per_pop = up_optimization_instance.population.population_size  # Number of solutions in the population
    num_genes = up_optimization_instance.genome_size  # Number of genes in each solution
    solution_space = gene_space.as_range() * num_genes

    ga_instance = pygad.GA(
        num_generations=1,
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