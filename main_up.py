#!/usr/bin/env python

import source.reference_trajectory as reference_trajectory
import source.track as track
import source.setpoint as setpoint
import source.control_algorithm as control_algorithm  
import source.gene_space as gene_space
import source.population as population
import source.optimization as optimization
import numpy as np

def fitness_func(ga_instance, solution, solution_idx):
    raise NotImplementedError("This function is not implemented in this context.")

def custom_initial_population(pop_size, num_genes):    
    raise NotImplementedError("This function is not implemented in this context.")

def restore_initial_population(pop_size, individual):
    raise NotImplementedError("This function is not implemented in this context.")

def custom_mutation(offspring, ga_instance):
    raise NotImplementedError("This function is not implemented in this context.")

def custom_crossover(parents, offspring_size, ga_instance):
    raise NotImplementedError("This function is not implemented in this context.")

if __name__ == "__main__":

    rng = np.random.default_rng(1)

    track_name = "Silverstone"  # Example track name

    track = track.Track(track_name)

    velocity_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=200.0
    )

    distance_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=track.track_length,
    )

    lateral_nucleus = gene_space.NucleotideSpace(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=track.max_lateral_distance, 
        min_value=-track.max_lateral_distance
    )

    gene_space = gene_space.GeneSpace(
        velocity_nucleus=velocity_nucleus,
        distance_nucleus=distance_nucleus,
        lateral_nucleus=lateral_nucleus
    )

    reference_trajectory = reference_trajectory.ReferenceTrajectory(track)

    setpoints = reference_trajectory.get_initial_setpoints(
        minimal_velocity=10.0,
        curvature_threshold=0.01,
        minimal_straight_length=10.0,
        number_of_setpoints_per_turn=10,
        max_orthogonal_shift=5.0
    )

    up_optimization_instance = optimization.Optimization(
        distance_to_collapse_in=0.5,
        genome_size_in=len(setpoints),
        section_length_in=1.0,
        population_in=population.Population(population_size_in=100, mating_pool_size_in=50),
        gene_space_in=gene_space
    )

    #setpoints_collapsed = up_optimization_instance.collapse(setpoints)

    reference_points = reference_trajectory.to_reference_points(setpoints, 100)
    file_name = reference_trajectory.save_reference_points(reference_points, track_name, "results")
    control_algorithm = control_algorithm.ControlAlgorithm()
    run_result = control_algorithm.run_on_trajectory(file_name)