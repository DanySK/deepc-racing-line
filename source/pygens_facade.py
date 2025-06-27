from source.learning_universal_setpoint import LearningUniversalSetPoint
import copy

class PyGensFacade(LearningUniversalSetPoint):
    """
    A facade class for PyGAD learning, inheriting from LearningUniversalSetPoint.
    This class is designed to provide a simplified interface for using PyGAD
    functionalities within the context of learning setpoints.
    """
    def __init__(self, track_name: str):
        super().__init__(track_name)
        self.output_folder += "_PYGAD"

    def mutation_timestamp_fixed(self, number, random_number: float):
        """
        Mutates the timestamp of a setpoint.
        This method adjusts the timestamp of a specific setpoint by reducing it by a 
        fraction of its current value. The fraction is determined by a random number 
        scaled by the `timeshare_max` attribute.
        Args:
            number (int): The index of the setpoint to mutate.
            random_number (float): A random value between 0 and 1 used to scale the mutation.
        Attributes:
            self.setpoints (list): A list of setpoints with their timestamps.
            self.timeshare_max (float): The maximum fraction of the timestamp that can be adjusted.
        Returns:
            None
        """
        if number == 0:
            self.last_initial_velocity = self.initial_velocity
            self.last_changed_setpoint = None
            self.initial_velocity = (1 + (random_number * self.timeshare_max)) * self.initial_velocity_min
        else:
            self.last_changed_setpoint = copy.copy(self.setpoints[number])
            self.last_initial_velocity = None

            self.setpoints[number].timestamp = (1.0 - (random_number * self.timeshare_max)) * self.setpoints[number].max_timestamp

    def mutation_shift_float(self, number, random_number: float, perpendicular=True):
        """
        Mutates the shift of a setpoint.
        This method modifies the shift of a setpoint based on the given parameters.
        Attributes:
            self.setpoints (list): A list of setpoints with their shifts.
        Returns:
            None
        """

        self.last_changed_setpoint = copy.copy(self.setpoints[number])
        self.last_initial_velocity = None

        if perpendicular:
            shift = random_number * self.orthogonalshift_max * 2 - self.orthogonalshift_max
            self.setpoints[number].orthogonalshift += shift * self.timeshare_max
        else:
            raise NotImplementedError("Non-perpendicular shift mutation is not implemented.")
        self.setpoints[number].update_shifted_position()

    def mutation_timestamp_float(self, number, random_number: float):
        """
        Mutates the timestamp of a setpoint using a floating-point mutation.
        This method adjusts the timestamp of a specific setpoint by reducing it by a 
        fraction of its maximum value. The fraction is determined by a random number 
        scaled by the `timeshare_max` attribute.
        Args:
            number (int): The index of the setpoint to mutate.
            random_number (float): A random value between 0 and 1 used to scale the mutation.
        Attributes:
            self.setpoints (list): A list of setpoints with their timestamps.
            self.timeshare_max (float): The maximum fraction of the timestamp that can be adjusted.
        Returns:
            None
        """

        if number == 0:
            self.last_initial_velocity = self.initial_velocity
            self.last_changed_setpoint = None
            step = random_number * self.initial_velocity_min - (self.initial_velocity_min/2.0)
            self.initial_velocity += step * self.timeshare_max
        else:
            self.last_changed_setpoint = copy.copy(self.setpoints[number])
            self.last_initial_velocity = None
            step = random_number * self.setpoints[number].max_timestamp - (self.setpoints[number].max_timestamp/2.0)
            self.setpoints[number].timestamp += step*self.timeshare_max


    def set_pygad_solution(self, solution):
        if not self.is_setpoints_generated:
            raise ValueError("Setpoints must be generated before setting a PyGAD solution.")
        
        if len(solution) != len(self.setpoints)*2:
            raise ValueError("Solution length must match the number of setpoints.")
        
        for i in range(len(self.setpoints)):
            self.mutation_shift_float(i, solution[i*2])
            self.mutation_timestamp_float(i, solution[i*2 + 1])
    