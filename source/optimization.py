#!/usr/bin/env python

import sys
import numpy as np
from scipy.interpolate import splprep, splev
sys.path.append("source")
from source.setpoint import SetPoint
from source.gene_space import GeneSpace
from source.population import Population

singleton = None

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
