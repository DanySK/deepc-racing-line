import numpy as np
from scipy.interpolate import splprep, splev
from deprecated import deprecated
from typing import Literal
import copy
import DeePC.source.deepc_tracking as deepc_tracking

import source.learning_genetic as learning_genetic

class LearningMetaGenetic(learning_genetic.LearningGenetic):

    def __init__(self, track_name: str):
        super().__init__(track_name)

        self.metawindow = 16
        self.max_probability = 0.9
        self.min_probability = 0.1

        self.list_of_recombination = []
        self.list_of_timemutation = []
        self.list_of_shiftmutation = []

        self.last_action = None

    def default_population(self):
        """
        Initialize the population with a default set of trajectories.
        """
        super().default_population()
        self.list_of_recombination = [False] * self.metawindow
        self.list_of_timemutation = [True] * self.metawindow
        self.list_of_shiftmutation = [False] * self.metawindow

    def custom_population(self):
        """
        Initialize the population with a default set of trajectories.
        """

        self.population_list.clear()

        if not self.is_setpoints_generated:
            raise ValueError("Setpoints have not been generated. Please generate and customize setpoints before initializing the population.")
        
        self.number_of_setpoints = len(self.setpoints)
        for i in range(self.number_of_setpoints):
            self.setpoints[i].id = i

        for idx, each in enumerate(self.setpoints):
            each.update_shifted_position()
            if not idx == 0:
                distance = np.linalg.norm(np.array([self.setpoints[idx].get_position_x(), self.setpoints[idx].get_position_y()]) - np.array([self.setpoints[idx-1].get_position_x(), self.setpoints[idx-1].get_position_y()]))
                time = distance / self.minimal_velocity
                self.setpoints[idx].set_safe_timestamp(time)
                self.setpoints[idx].id = idx

        self.trajectory_update()
        self.plot_path()
        self.run_simulation(max_tracking_error=50.0)
        
        is_car_on_track = self.is_trajectory_on_the_track()
        if not is_car_on_track:
            raise ValueError("The trajectory is not on the track. Please check the setpoints and ensure they are valid.")
        all_in_one = (self.laptime, self.rss, copy.deepcopy(self.setpoints))
        for i in range(self.population_size):
            self.population_list.append(copy.deepcopy(all_in_one))
        self.laptime_progress.append(self.laptime)
        self.discard_trajectory()
        

        self.list_of_recombination = [False] * self.metawindow
        self.list_of_timemutation = [True] * self.metawindow
        self.list_of_shiftmutation = [False] * self.metawindow

    def start_action(self, action_type: Literal['recombination', 'timemutation', 'shiftmutation']):
        if self.last_action is not None:
            raise ValueError("Action has been selected.")
        self.last_action = action_type

    def end_action(self, result: bool):
        if self.last_action == 'recombination':
            self.list_of_recombination.append(result)
            self.list_of_recombination.pop(0)  # Remove the first element to keep the list size consistent
        elif self.last_action == 'timemutation':
            self.list_of_timemutation.append(result)
            self.list_of_timemutation.pop(0)  # Remove the first element to keep the list size consistent
        elif self.last_action == 'shiftmutation':
            self.list_of_shiftmutation.append(result)
            self.list_of_shiftmutation.pop(0)  # Remove the first element to keep the list size consistent
        else:
            raise ValueError("Invalid action type. Must be one of 'recombination', 'timemutation', or 'shiftmutation'.")
        self.last_action = None
    
    def metagenetic_engine(self, number_of_attempts: int = 10000):
        """
        Run the genetic algorithm for a specified number of attempts.
        
        Args:
            number_of_attempts (int): The number of attempts to run the genetic algorithm.
        """

        if number_of_attempts > 10000:
            raise ValueError("Number of attempts should not exceed 10000.")

        rng = np.random.default_rng(2)
        self.default_population()

        random_setpoint = list(rng.integers(0, self.number_of_setpoints, 10000))
        random_selector = list(rng.integers(0, self.population_size, 2*10000))
        random_doubles = list(rng.uniform(0.0,1.0, 3*10000))

        for i in range(number_of_attempts):
            action = float(random_doubles.pop(0))

            rec_n = self.list_of_recombination.count(True)
            timemut_n = self.list_of_timemutation.count(True)
            shiftmut_n = self.list_of_shiftmutation.count(True)

            if rec_n + timemut_n + shiftmut_n > 0:
                dyn_recombination_probability = (timemut_n + shiftmut_n) / (rec_n + timemut_n + shiftmut_n)

                if dyn_recombination_probability > self.max_probability:
                    dyn_recombination_probability = self.max_probability
                if dyn_recombination_probability < self.min_probability:
                    dyn_recombination_probability = self.min_probability

                dyn_mutation_probability = timemut_n / (rec_n + timemut_n + shiftmut_n)

                if dyn_mutation_probability > self.max_probability:
                    dyn_mutation_probability = self.max_probability
                if dyn_mutation_probability < self.min_probability:
                    dyn_mutation_probability = self.min_probability

            else:
                dyn_recombination_probability = self.max_probability
                dyn_mutation_probability = self.min_probability

            if action > dyn_recombination_probability:
                self.recombination(int(random_selector.pop(0)), int(random_selector.pop(0)))
                self.start_action('recombination')
            else:
                self.load_trajectory_from_population(int(random_selector.pop(0)))
                action = float(random_doubles.pop(0))
                if action > dyn_mutation_probability:
                    self.mutation_timestamp(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))
                    self.start_action('timemutation')
                else:
                    self.mutation_shift(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))
                    self.start_action('shiftmutation')
            
            result = self.simulation_pipeline()
            self.end_action(result)

    def metacarlo_engine(self, number_of_attempts: int = 10000):
        """
        Run the genetic algorithm for a specified number of attempts.
        
        Args:
            number_of_attempts (int): The number of attempts to run the genetic algorithm.
        """

        if number_of_attempts > 10000:
            raise ValueError("Number of attempts should not exceed 10000.")

        rng = np.random.default_rng(2)
        self.default_population()

        random_setpoint = list(rng.integers(0, self.number_of_setpoints, 10000))
        random_doubles = list(rng.uniform(0.0,1.0, 3*10000))

        for i in range(number_of_attempts):
            action = float(random_doubles.pop(0))

            timemut_n = self.list_of_timemutation.count(True)
            shiftmut_n = self.list_of_shiftmutation.count(True)

            if timemut_n + shiftmut_n > 0:
                dyn_mutation_probability = shiftmut_n / (timemut_n + shiftmut_n)
                if dyn_mutation_probability > self.max_probability:
                    dyn_mutation_probability = self.max_probability
                if dyn_mutation_probability < self.min_probability:
                    dyn_mutation_probability = self.min_probability
            else:
                dyn_mutation_probability = self.min_probability

            self.load_trajectory_from_population(0) # Load the best trajectory from the population
            action = float(random_doubles.pop(0))
            if action > dyn_mutation_probability:
                self.mutation_timestamp(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))
                self.start_action('timemutation')
            else:
                self.mutation_shift(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))
                self.start_action('shiftmutation')
            
            result = self.simulation_pipeline()
            if result:
                self.visualization_list.clear()
                self.add_visualization_list(True)
            self.end_action(result)
    

