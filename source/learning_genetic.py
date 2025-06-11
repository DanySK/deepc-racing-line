
import numpy as np
from scipy.interpolate import splprep, splev
import source.learning_universal_setpoint as learning_universal_setpoint
from deprecated import deprecated
import copy

class LearningGenetic(learning_universal_setpoint.LearningUniversalSetPoint):

    def __init__(self, track_name: str):
        super().__init__(track_name)
        self.population_size = 10
        self.recombination_probability = 0.8
        self.mutation_probability = 0.5
        self.laptime_progress = []

        self.population_list = []

    def default_population(self):
        """
        Initialize the population with a default set of trajectories.
        """

        self.population_list.clear()
        self.generate_setpoints()
        self.number_of_setpoints = len(self.setpoints)
        self.trajectory_update()
        self.run_simulation(max_tracking_error=50.0)
        all_in_one = (self.laptime, self.rss, copy.deepcopy(self.setpoints))
        for i in range(self.population_size):
            self.population_list.append(copy.deepcopy(all_in_one))
        self.laptime_progress.append(self.laptime)
        self.discard_trajectory()

    def plot_laptime_progress(self, ax, label='Laptime Progress'):
        """
        Plot the laptime progress over generations.
        
        Args:
            ax: The matplotlib axis to plot on.
        """
        if not self.laptime_progress:
            raise ValueError("No laptime progress data available.")
        
        ax.plot(self.laptime_progress, label=label)
        ax.set_xlabel('Generation')
        ax.set_ylabel('Laptime (s)')
        ax.set_title('Laptime Progress Over Generations')
        ax.legend()
        ax.grid(True)


    def selection(self):
        sorted_data = sorted(self.population_list, key=lambda x: (x[0], x[1]))
        self.population_list = copy.deepcopy(sorted_data[:self.population_size])
        self.laptime_progress.append(self.population_list[0][0])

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
        self.is_setpoints_generated = True
        
    def is_the_worst(self):
        if self.laptime < self.population_list[-1][0]:
            return True
        elif self.laptime == self.population_list[-1][0] and self.rss < self.population_list[-1][1]:
            return True
        return False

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
            self.laptime_progress.append(self.population_list[0][0])
            return False
        
        result = self.is_the_worst()
        self.add_to_population()
        self.selection()
        self.discard_trajectory()
        return result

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
        self.is_setpoints_generated = True

    def genetic_engine(self, number_of_attempts: int = 10000):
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
            if action > self.recombination_probability:
                self.recombination(int(random_selector.pop(0)), int(random_selector.pop(0)))
            else:
                self.load_trajectory_from_population(int(random_selector.pop(0)))
                action = float(random_doubles.pop(0))
                if action > self.mutation_probability:
                    self.mutation_timestamp(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))
                else:
                    self.mutation_shift(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))
            
            self.simulation_pipeline()

    def monte_carlo_engine(self, number_of_attempts: int = 10000):
        """
        Run the Monte Carlo simulation for a specified number of attempts.
        
        Args:
            number_of_attempts (int): The number of attempts to run the Monte Carlo simulation.
        """
        if number_of_attempts > 10000:
            raise ValueError("Number of attempts should not exceed 10000.")

        rng = np.random.default_rng(2)
        self.default_population()

        random_setpoint = list(rng.integers(0, self.number_of_setpoints, 10000))
        random_doubles = list(rng.uniform(0.0,1.0, 2*10000))

        for i in range(number_of_attempts):
            self.load_trajectory_from_population(0) # Load the best trajectory from the population
            action = float(random_doubles.pop(0))
            if action > self.mutation_probability:
                self.mutation_timestamp(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))
            else:
                self.mutation_shift(int(random_setpoint.pop(0)), float(random_doubles.pop(0)))      
            
            self.simulation_pipeline()

