#!/usr/bin/env python

import sys
import numpy as np
from scipy.interpolate import splprep, splev
sys.path.append("source")
from source.setpoint import SetPoint
from abc import ABC, abstractmethod

class AbstractGeneSpace(ABC):
    @abstractmethod
    def mutate(self):
        """
        Mutates the current instance according to the specific mutation logic defined in subclasses.
        This method should be overridden by subclasses to implement custom mutation behavior.
        Raises:
            NotImplementedError: If the method is not implemented in a subclass.
        """
        raise NotImplementedError("Subclasses must implement this method.")

class NucleotideSpace(AbstractGeneSpace):
    def __init__(
            self,                 
            probability_in: float, 
            standard_deviation_in: float, 
            max_value: float, 
            min_value: float = 0.0,
        ) -> None:
        """
        Initializes the object with specified probability, standard deviation, and value range.
        Args:
            probability_in (float): Probability value, must be between 0 and 1.
            standard_deviation_in (float): Standard deviation, must be non-negative.
            max_value (float): Maximum value of the range.
            min_value (float, optional): Minimum value of the range. Defaults to 0.0.
        Returns:
            None
        Notes:
            - Raises ValueError if probability_in is not in [0, 1].
            - Raises ValueError if standard_deviation_in is negative.
            - Raises ValueError if min_value is not less than max_value.
        """
        if probability_in < 0 or probability_in > 1:
            raise ValueError("Probability must be between 0 and 1.")
        if standard_deviation_in < 0:
            raise ValueError("Standard deviation must be non-negative.")
        if min_value >= max_value:
            raise ValueError("Minimum value must be less than maximum value.")
        
        self.probability = probability_in
        self.standard_deviation = standard_deviation_in
        self.range = (min_value, max_value)
        

    def mutate(self, value, rng: np.random.Generator = np.random.default_rng()):
        """
        Converts the gene nucleus to a SetPoint object.
        Returns:
            SetPoint: A SetPoint object initialized with the gene's attributes.
        """
        if rng.random() < self.probability:
            if value is not None:
                value = rng.normal(
                    value,
                    self.standard_deviation
                )
                return np.clip(value, self.range[0], self.range[1])
            else:
                return value
        else:
            return value

class GeneSpace(AbstractGeneSpace):
    def __init__(self, 
            velocity_nucleus: NucleotideSpace,
            distance_nucleus: NucleotideSpace,
            lateral_nucleus: NucleotideSpace
        ):
        """
        Initializes the object with a list of GeneNucleus instances.
        Args:
            nucleus_list (list[GeneNucleus]): A list containing instances of GeneNucleus.
        Returns:
            None
        Notes:
            - Raises ValueError if the nucleus_list is empty.
            - Raises TypeError if any element in nucleus_list is not an instance of GeneNucleus.
        """
        self.velocity_nucleus = velocity_nucleus
        self.distance_nucleus = distance_nucleus
        self.lateral_nucleus = lateral_nucleus

    def mutate(self, setpoint: SetPoint, rng: np.random.Generator = np.random.default_rng()) -> SetPoint:
        """
        Mutates the given SetPoint by applying Gaussian noise to its attributes.

        This method generates a new SetPoint instance by mutating the velocity, distance from start,
        and lateral distance attributes of the input setpoint using their respective nucleus mutators.

        Args:
            setpoint (SetPoint): The original SetPoint object to be mutated.

        Returns:
            SetPoint: A new SetPoint object with mutated velocity, distance from start, and lateral distance.

        Notes:
            - The mutation is performed by the corresponding nucleus objects for each attribute.
            - The original setpoint is not modified; a new instance is returned.
            - The specifics of the mutation (e.g., standard deviation of Gaussian noise) depend on the implementation of the nucleus mutators.
        """
        # Mutate the setpoint by adding Gaussian noise to its attributes
        new_velocity = self.velocity_nucleus.mutate(setpoint.velocity, rng)
        new_distance = self.distance_nucleus.mutate(setpoint.distance_from_start, rng)
        new_lateral = self.lateral_nucleus.mutate(setpoint.lateral_distance, rng)
        return SetPoint(new_distance, new_lateral, new_velocity)
    
    def as_range(self):
        """
        Converts the gene nucleus to a SetPoint object.
        Returns:
            SetPoint: A SetPoint object initialized with the gene's attributes.
        """
        distance_one = {'low': self.distance_nucleus.range[0], 'high': self.distance_nucleus.range[1]}
        lateral_one = {'low': self.lateral_nucleus.range[0], 'high': self.lateral_nucleus.range[1]}
        velocity_one = {'low': self.velocity_nucleus.range[0], 'high': self.velocity_nucleus.range[1]}
        return [distance_one, lateral_one, velocity_one]