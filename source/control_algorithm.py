#!/usr/bin/env python

import sys
import numpy as np
sys.path.append("DeePC/source")
sys.path.append("source")
import DeePC.source.deepc_tracking as deepc_tracking

class RunResult:
    def __init__(self,                
                 success_in: bool, 
                 actual_trajectory_in: np.ndarray, 
                 lap_time_in: float
                ):  
        """
        Initializes the control algorithm with the result status, actual trajectory, and lap time.
        Args:
            success_in (bool): Indicates whether the control algorithm was successful.
            actual_trajectory_in (np.ndarray): The actual trajectory followed, represented as a NumPy array.
            lap_time_in (float): The time taken to complete the lap.
        Returns:
            None
        Notes:
            - The attributes `success`, `actual_trajectory`, and `lap_time` are set based on the provided arguments.
            - Assumes that `actual_trajectory_in` is a properly shaped NumPy array.
        """
        self.success = success_in
        self.actual_trajectory = actual_trajectory_in
        self.lap_time = lap_time_in

    def distance_error(self, reference_trajectory: np.ndarray) -> float:
        """
        Calculates the Euclidean distance error between the actual trajectory and a reference trajectory.
        Args:
            reference_trajectory (np.ndarray): The reference trajectory as a NumPy array of shape (N, D),
                where N is the number of trajectory points and D is the dimensionality of each point.
        Returns:
            np.ndarray: An array of Euclidean distances between corresponding points in the actual and reference trajectories.
        Notes:
            - The method assumes that `self.actual_trajectory` is a NumPy array of the same shape as `reference_trajectory`.
            - Raises a ValueError if the lengths of the trajectories do not match.
            - The distance is computed for each pair of corresponding points along the trajectories.
        """        
        if len(self.actual_trajectory) != len(reference_trajectory):
            raise ValueError("Trajectories must have the same length for distance error calculation.")
        
        distances = np.linalg.norm(self.actual_trajectory - reference_trajectory, axis=1)
        return distances
    
    def lateral_distance_error(self, reference_trajectory: np.ndarray) -> float:
        """
        Calculates the lateral distance error between the actual and reference trajectories.
        This method computes the absolute difference in the lateral (y-axis) positions
        between the actual trajectory and a given reference trajectory for each point.
        Args:
            reference_trajectory (np.ndarray): 
                A NumPy array of shape (N, 2) representing the reference trajectory,
                where N is the number of trajectory points and the second dimension
                corresponds to [x, y] coordinates.
        Returns:
            np.ndarray: 
                A NumPy array containing the absolute lateral (y-axis) distance errors
                between the actual and reference trajectories at each point.
        Notes:
            - The actual trajectory (`self.actual_trajectory`) must be set and have the same
              length as the reference trajectory.
            - Raises a ValueError if the lengths of the trajectories do not match.
            - Only the y-coordinates are considered for lateral error calculation.
        """
        
        if len(self.actual_trajectory) != len(reference_trajectory):
            raise ValueError("Trajectories must have the same length for lateral distance error calculation.")
        
        lateral_distances = np.abs(self.actual_trajectory[:, 1] - reference_trajectory[:, 1])
        return lateral_distances

    def speed_error(self, reference_trajectory: np.ndarray, frequency: float = 100.0) -> float:
        """
        Calculates the speed error between the actual and reference trajectories.
        This method computes the difference in speed at each timestep between the actual trajectory and a given reference trajectory. The speed at each timestep is estimated by taking the norm of the difference between consecutive trajectory points and scaling by the provided frequency.
        Args:
            reference_trajectory (np.ndarray): The reference trajectory as a NumPy array of shape (N, D), where N is the number of timesteps and D is the dimensionality of the trajectory.
            frequency (float, optional): The sampling frequency in Hz used to scale the speed calculation. Defaults to 100.0.
        Returns:
            np.ndarray: An array of speed errors at each timestep (length N-1), computed as the difference between actual and reference speeds.
        Notes:
            - Both `self.actual_trajectory` and `reference_trajectory` must have the same length.
            - The method raises a ValueError if the trajectory lengths do not match.
            - The returned speed errors array has length one less than the input trajectories due to the use of `np.diff`.
        """
        
        if len(self.actual_trajectory) != len(reference_trajectory):
            raise ValueError("Trajectories must have the same length for speed error calculation.")
        
        actual_speeds = np.linalg.norm(np.diff(self.actual_trajectory, axis=0), axis=1) * frequency
        reference_speeds = np.linalg.norm(np.diff(reference_trajectory, axis=0), axis=1) * frequency
        
        speed_errors = actual_speeds - reference_speeds
        return speed_errors
    
    def __str__(self):
        return f"RunResult(success={self.success}, lap_time={self.lap_time})"

class ControlAlgorithm:
    def __init__(self, parameters_in: dict = {}):
        """
        Initializes the control algorithm with the provided parameters.
        Args:
            parameters_in (dict): A dictionary containing parameters for the control algorithm.
        Returns:
            None
        Notes:
            - The parameters should include keys like 'max_tracking_error', 'N', 'lambda_g', and 'prediction_horizon'.
            - The method should be implemented in subclasses to define specific control logic.
            - Raises NotImplementedError if called directly on ControlAlgorithm.
        """
        self.parameters = parameters_in
        

    def run_on_trajectory(self, trajectory_name: str) -> RunResult:
        N = 100
        parameters = {
            "Q": [1, 1, 1, 100],
            "R": [0.0, 0.0],
            "prediction_horizon": 8,
            "algorithm": "deepc",
            "save_folder": "results",
            "lambda_g": 10.0 * float(N) / 100.0,
            "lambda_y": [2e2] * 4,
            "N": N,
            "max_tracking_error": 50.0,
            "pacejka_D": 1.6,
            "track": trajectory_name,
            "track_upper_bound": 100.0,
        }
        parameters.update(self.parameters)
        obj = deepc_tracking.DEEPC_Tracking(parameters)
        simulation_results = obj.trajectory_tracking()
        run_result = RunResult(
            success_in=not obj.state.is_error(),
            actual_trajectory_in=simulation_results,
            lap_time_in=len(simulation_results) / 100.0  # Assuming 100 Hz frequency for lap time calculation
        )
        return run_result
        