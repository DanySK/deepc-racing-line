#!/usr/bin/env python

import sys
import numpy as np
sys.path.append("source")
from source.setpoint import SetPoint

class Population:
    def __init__(self,                
                 population_size_in: int, 
                 mating_pool_size_in: int, 
                ):
        """
        Initializes the population and mating pool sizes for the class.
        Args:
            population_size_in (int): The total number of individuals in the population.
            mating_pool_size_in (int): The number of individuals selected for the mating pool.
        Returns:
            None
        Notes:
            This constructor sets up the initial configuration for population-based algorithms, such as genetic algorithms or evolutionary strategies.
        """
        self.population_size = population_size_in
        self.mating_pool_size = mating_pool_size_in

    def crossover(self, parents: list):
        """
        Performs crossover between two parent individuals to produce offspring.
        Args:
            parents (list or array-like): A list or array containing two parent individuals.
        Returns:
            The offspring produced from the crossover.
        Notes:
            This method implements a specific crossover strategy, such as one-point or uniform crossover.
        """
        # Implement crossover logic here
        raise NotImplementedError("Crossover method not implemented.")
    
    def initialize_population(self, setpoints: list[SetPoint]):
        """
        Initializes the population as a list of lists, each containing the provided setpoints.
        Args:
            setpoints (list[SetPoint]): The setpoints to be repeated for each individual.
        Returns:
            list: A list of individuals, each represented as a list of setpoints.
        """
        individual = []
        for sp in setpoints:
            individual += sp.as_array()
        population = [individual.copy() for _ in range(self.population_size)]
        return population
