import learning_engine
import learning_velocity
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt
import source.setpoint as sp
import source.universal_setpoint as usp
import source.learning_setpoint as learning_setpoint
from deprecated import deprecated
import base64
import hashlib
import os
import csv
import copy

class LearningUniversalSetPoint(learning_setpoint.LearningSetPoint):

    def __init__(self, track_name: str):
        super().__init__(track_name)
        self.orthogonalshift_max = 10.0
        self.timeshare_max = 0.2
        self.initial_velocity_min = self.initial_velocity
        self.output_folder += "Gens"
        self.last_changed_setpoint = None
        self.last_initial_velocity = None

    def distance_of_centerline(self, index) -> float:
        """
        Calculate the distance from the start of the centerline to a given index.
        Args:
            index (int): The index of the point in the centerline.
        Returns:
            float: The distance from the start of the centerline to the given index.
        """
        distance = 0.0
        for i in range(1, index + 1):
            distance += np.linalg.norm(np.array(self.centerline[i]) - np.array(self.centerline[i - 1]))
        return distance

    def compute_constant_timestamp(self):
        if self.is_setpoints_generated == False:
            raise ValueError("Setpoints have not been generated yet. Call generate_setpoints() first.")
        
        for idx, each in enumerate(self.setpoints):
            each.update_shifted_position()
            if not idx == 0:
                distance = np.linalg.norm(np.array([self.setpoints[idx].get_position_x(), self.setpoints[idx].get_position_y()]) - np.array([self.setpoints[idx-1].get_position_x(), self.setpoints[idx-1].get_position_y()]))
                time = distance / self.minimal_velocity
                self.setpoints[idx].set_safe_timestamp(time)
                self.setpoints[idx].id = idx


    def generate_setpoints(self):
        """
        Generates a sequence of setpoints based on the curvature of the centerline.
        This method processes the centerline and its curvature to generate a series of 
        setpoints for a vehicle's trajectory. The setpoints include straight-line speed 
        points, braking points, and cornering points (entry, apex, and exit). The method 
        ensures that the setpoints are generated only once unless explicitly cleared.
        Steps:
        1. Clears existing setpoints if they are already generated.
        2. Computes the curvature of the centerline.
        3. Iterates through the curvature data to identify straight and cornering segments.
        4. Adds appropriate setpoints for straight-line speed, braking, and cornering 
           (entry, apex, and exit) based on curvature thresholds and segment lengths.
        5. Calculates safe timestamps for each setpoint based on distance and minimal velocity.
        Attributes:
            self.centerline (list): The centerline of the track as a list of points.
            self.curvature_threshold (float): The threshold to determine significant curvature.
            self.minimal_straight_length (int): The minimum length of a straight segment.
            self.minimal_velocity (float): The minimal velocity used for timestamp calculation.
            self.setpoints (list): A list to store the generated setpoints.
            self.is_setpoints_generated (bool): A flag indicating whether setpoints are already generated.
        Raises:
            ValueError: If the centerline or curvature data is invalid.
        Returns:
            None
        """

        if self.is_setpoints_generated == True:
            self.setpoints.clear()
            print("Setpoints cleared.")
        crl = self.centerline
        curvatures = self.curvature_of_centerline(crl)       

        turn_series = []
        brake_series = []

        for idx in range(len(curvatures)):

            if idx == 0:
                # First point
                first = usp.Universal_SetPoint(crl, 0.0, "Speed")
                self.setpoints.append(first) # Start point
                continue
            
            if (curvatures[idx] > self.curvature_threshold or curvatures[idx] < -self.curvature_threshold) and curvatures[idx - 1] * curvatures[idx] > 0:
                turn_series.append(idx)

                if len(brake_series) > self.minimal_straight_length:
                    speed_index = brake_series[len(brake_series) // 3]
                    brake_index = brake_series[len(brake_series) // 3 * 2]

                    self.setpoints.append(usp.Universal_SetPoint(crl, self.distance_of_centerline(speed_index), "Speed")) # Speed point
                    self.setpoints.append(usp.Universal_SetPoint(crl, self.distance_of_centerline(brake_index), "Brake")) # Brake point
                brake_series.clear()

            else:
                if len(turn_series) > 2:
                    self.setpoints.append(usp.Universal_SetPoint(crl, self.distance_of_centerline(turn_series[0]), "Entry")) # Entry point
                if len(turn_series) > 1:
                    # Add mid point                      
                    mid_index = turn_series[len(turn_series) // 2]
                    self.setpoints.append(usp.Universal_SetPoint(crl, self.distance_of_centerline(mid_index), "Apex")) # Mid point
                if len(turn_series) > 2:
                    self.setpoints.append(usp.Universal_SetPoint(crl, self.distance_of_centerline(turn_series[-1]), "Exit")) # Exit point
                turn_series.clear()
                brake_series.append(idx)
        
        self.setpoints.append(usp.Universal_SetPoint(crl, self.distance_of_centerline(idx), "Brake")) # Finish point
        
        self.is_setpoints_generated = True
        self.compute_constant_timestamp()

    def mutation_timestamp(self, number, random_number: float):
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
            step = random_number * self.initial_velocity * self.timeshare_max
            self.initial_velocity -= step
        else:
            self.last_changed_setpoint = copy.copy(self.setpoints[number])
            self.last_initial_velocity = None

            step = random_number * self.setpoints[number].timestamp * self.timeshare_max
            self.setpoints[number].timestamp -= step

    
    def mutation_shift(self, number, random_number: float, perpendicular=True):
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
            self.setpoints[number].orthogonalshift = shift
        else:
            if number > 0:
                lower = self.setpoints[number-1].disntance_from_start
            else:
                lower = 0.0
            if number < len(self.setpoints) - 1:
                upper = self.setpoints[number+1].disntance_from_start
            else:
                upper = self.setpoints[number].disntance_from_start
            absolute_shift = random_number * (upper - lower) + lower
            relative_shift = absolute_shift - self.setpoints[number].disntance_from_start
            self.setpoints[number].directionalshift = relative_shift
        self.setpoints[number].update_shifted_position()

    def save_trajectory(self, trajectory):
        '''
        Saves the setpoint parameters of a trajectory to a CSV file with a unique hash-based filename.
        This method generates a unique hash for the trajectory's setpoint parameters, encodes it in 
        base64, and uses it to create a filename. The trajectory data is then saved to a CSV file 
        in the specified output folder.
            - Extracts parameters from each setpoint in `self.setpoints`.
            - Generates a unique hash for the setpoint parameters using MD5 and encodes it in base64.
            - Saves the setpoint parameters to a CSV file in the specified output folder, using a 
            None
        Raises:
            OSError: If there is an issue creating the output folder or writing to the file.
        Example:
            >>> obj = YourClass()
            >>> obj.save_trajectory()
            Trajectory saved to /path/to/output_folder/track_name<hash>.csv
        '''
        super().save_trajectory(trajectory)

        setpoint_params = []
        for each in self.setpoints:
            setpoint_params.append(each.get_parameters())

        output_file = os.path.join(self.output_folder, self.track_name+"Gens"+self.hash+".csv")

        with open(output_file, mode='w', newline='') as csv_file:
            csv_writer = csv.writer(csv_file, delimiter='\t')
            csv_writer.writerows(setpoint_params)

        print(f"Trajectory saved to {output_file}")

    def restore_last_mutation(self):
        if self.last_initial_velocity is not None:
            self.initial_velocity = self.last_initial_velocity
            self.last_initial_velocity = None
            self.last_changed_setpoint = None
        elif self.last_changed_setpoint is not None:
            id = self.last_changed_setpoint.id
            self.setpoints[id] = copy.copy(self.last_changed_setpoint)
            self.last_changed_setpoint = None
            self.last_initial_velocity = None
        else:
            raise Exception("No mutation to restore. The last_changed_setpoint is None.")
