#!/usr/bin/env python

import sys
import numpy as np
from scipy.interpolate import splprep, splev
sys.path.append("source")
from source.up_setpoint import SetPoint
from source.up_gene_space import GeneSpace
from source.up_population import Population

class Optimization:
    def __init__(self,                 
                 distance_to_collapse_in: float, 
                 genome_size_in: int, 
                 section_length_in: float, 
                 population_in: Population, 
                 gene_space_in: GeneSpace
            ):
        """
        Initializes the optimization class with parameters related to genetic algorithm configuration and problem constraints.
        Args:
            distance_to_collapse_in (float): The threshold distance at which collapse is considered to occur.
            genome_size_in (int): The size of the genome for each individual in the population.
            section_length_in (float): The length of each section in the optimization problem.
            population_size_in (int): The number of individuals in the population.
            gene_space_in (GeneSpace): The space of possible gene values for the genetic algorithm.
        Returns:
            None
        Notes:
            - This constructor sets up the initial state of the optimization object.
            - The `GeneSpace` type should be defined elsewhere in the codebase.
        """
        self.distance_to_collapse = distance_to_collapse_in
        self.genome_size = genome_size_in
        self.section_length = section_length_in
        self.population = population_in
        self.gene_space = gene_space_in

    def collapse(self, setpoints: list[SetPoint]):
        setpoints_in = setpoints.copy()
        setpoints_out = []
        changed = True
        while changed:
            changed = False
            for i in range(len(setpoints_in)):
                if i == 0:
                    setpoints_out.append(setpoints_in[0])
                    continue
                # Check the distance to collapse
                if setpoints_in[i].distance_from_start - setpoints_in[i-1].distance_from_start < self.distance_to_collapse:
                    if i > 1:
                        new_setpoint = setpoints_in[i-1].collapse(setpoints_in[i])
                        setpoints_out.append(new_setpoint)
                        changed = True
                else:
                    setpoints_out.append(setpoints_in[i])
            setpoints_in = setpoints_out.copy()
            setpoints_out.clear()
        return setpoints_in
