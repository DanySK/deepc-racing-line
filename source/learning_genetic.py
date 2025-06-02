import learning_engine
import learning_velocity
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt
import source.setpoint as sp
import source.universal_setpoint as usp
import source.learning_universal_setpoint as learning_universal_setpoint
from deprecated import deprecated
import base64
import hashlib
import os
import csv
import copy
import DeePC.source.deepc_tracking as deepc_tracking

class LearningGenetic(learning_universal_setpoint.LearningUniversalSetPoint):

    def __init__(self, track_name: str):
        super().__init__(track_name)
        self.population_size = 10

        self.population_list = []

    def default_population(self):
        """
        Initialize the population with a default set of trajectories.
        """

        self.population_list.clear()
        self.generate_setpoints()
        self.trajectory_update()
        self.run_simulation(max_tracking_error=50.0)
        all_in_one = (self.laptime, self.rss, copy.deepcopy(self.setpoints))
        for i in range(self.population_size):
            self.population_list.append(copy.deepcopy(all_in_one))
        self.discard_trajectory()

    def selection(self):
        sorted_data = sorted(self.population_list, key=lambda x: (x[0], x[1]))
        self.population_list = copy.deepcopy(sorted_data[:self.population_size])

    def load_trajectory_from_population(self, population_number: int):
        """
        Load a trajectory from the population list based on the given index.
        
        Args:
            population_number (int): Index of the trajectory in the population list.
        
        Returns:
            list: The setpoints of the selected trajectory.
        """
        if population_number < 0 or population_number >= len(self.population_list):
            raise IndexError("Population number out of range.")
        
        self.setpoints = copy.deepcopy(self.population_list[population_number][2])
        
    def add_to_population(self):
        """
        Add the current set of setpoints to the population list.
        """
        if not self.is_trajectory_on_the_track():
            raise ValueError("Trajectory must be on the track before adding to population.")
        all_in_one = (self.laptime, self.rss, copy.deepcopy(self.setpoints))
        self.population_list.append(all_in_one)
        self.discard_trajectory()

    def discard_trajectory(self):
        """
        Discard the current trajectory and reset the setpoints.
        """
        self.setpoints.clear()
        self.is_setpoints_generated = False

    def simulation_pipeline(self, max_tracking_error=50.0):
        self.trajectory_update()
        self.run_simulation(max_tracking_error=max_tracking_error)
        car_is_on_track = self.is_trajectory_on_the_track()
        if not car_is_on_track:
            self.discard_trajectory()
            return
        
        self.add_to_population()
        self.selection()

    def recombination(self, parent_number_A: int, parent_number_B: int):
        """
        Perform recombination between two parents to create a new set of setpoints.
        
        Args:
            parent1 (list): The first parent set of setpoints.
            parent2 (list): The second parent set of setpoints.
        
        Returns:
            list: A new set of setpoints created from the parents.
        """

        if self.is_setpoints_generated:
            raise ValueError("Setpoints must be empty before recombination.")

        parent_A = copy.deepcopy(self.population_list[parent_number_A][2])
        parent_B = copy.deepcopy(self.population_list[parent_number_B][2])

        for i in range(len(parent_A)):
            new_setpoint = copy.deepcopy(parent_A[i])
            new_setpoint.recombination(parent_B[i])
            self.setpoints.append(copy.deepcopy(new_setpoint))
