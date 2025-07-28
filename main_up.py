#!/usr/bin/env python

import source.up_reference_trajectory as up_reference_trajectory
import source.up_track as up_track
import source.up_setpoint as up_setpoint
import source.up_control_algorithm as up_control_algorithm  
import source.up_gene_space as up_gene_space
import source.up_population as up_population
import source.up_optimization as up_optimization
import numpy as np

if __name__ == "__main__":

    rng = np.random.default_rng(1)

    track_name = "Silverstone"  # Example track name

    track = up_track.Track(track_name)

    velocity_nucleus = up_gene_space.GeneNucleus(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=200.0
    )

    distance_nucleus = up_gene_space.GeneNucleus(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=track.track_length,
    )

    lateral_nucleus = up_gene_space.GeneNucleus(
        probability_in=0.5, 
        standard_deviation_in=0.1, 
        max_value=track.max_lateral_distance, 
        min_value=-track.max_lateral_distance
    )

    gene_space = up_gene_space.GeneSpace(
        velocity_nucleus=velocity_nucleus,
        distance_nucleus=distance_nucleus,
        lateral_nucleus=lateral_nucleus
    )

    reference_trajectory = up_reference_trajectory.ReferenceTrajectory(track)

    setpoints = reference_trajectory.get_initial_setpoints(
        minimal_velocity=10.0,
        curvature_threshold=0.01,
        minimal_straight_length=10.0,
        number_of_setpoints_per_turn=10,
        max_orthogonal_shift=5.0
    )

    up_optimization_instance = up_optimization.Optimization(
        distance_to_collapse_in=0.5,
        genome_size_in=len(setpoints),
        section_length_in=1.0,
        population_in=up_population.Population(population_size_in=100, mating_pool_size_in=50),
        gene_space_in=gene_space
    )

    #setpoints_collapsed = up_optimization_instance.collapse(setpoints)

    reference_points = reference_trajectory.get_reference_points(setpoints, 100)
    file_name = reference_trajectory.save_reference_points(reference_points, track_name, "results")
    up_control_algorithm = up_control_algorithm.ControlAlgorithm()
    run_result = up_control_algorithm.run_on_trajectory(file_name)