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

class LearningUniversalSetPoint(learning_setpoint.LearningSetPoint):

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
        for idx, each in enumerate(self.setpoints):
            each.update_shifted_position()
            if not idx == 0:
                distance = np.linalg.norm(np.array([self.setpoints[idx].get_position_x(), self.setpoints[idx].get_position_y()]) - np.array([self.setpoints[idx-1].get_position_x(), self.setpoints[idx-1].get_position_y()]))
                time = distance / self.minimal_velocity
                self.setpoints[idx].set_safe_timestamp(time)
                
        self.is_setpoints_generated = True
