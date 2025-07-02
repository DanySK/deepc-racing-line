#!/usr/bin/env python

import sys
import os
sys.path.append("DeePC/source")
sys.path.append("source")

import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.interpolate import splprep, splev
from shapely.geometry import Point, Polygon
import base64
import hashlib
import DeePC.source.deepc_tracking as deepc_tracking
import DeePC.source.graph as graph
import source.velocity_setpoint as vsp
from source.trajectory_generation import TrajectoryGeneration


class TrajectoryState:
    NONE = "None"
    SETPOINTS_GENERATED = "SetPointsGenerated"
    PATH_GENERATED = "PathGenerated"
    TRAJECTORY_GENERATED = "TrajectoryGenerated"
    TRAJECTORY_SAVED = "TrajectorySaved"
    TRAJECTORY_SIMULATED = "TrajectorySimulated"
    BEACON_FOUND = "BeaconFound"
    BEACON_EXTRACTED = "BeaconExtracted"
    BEACON_SAVED = "BeaconSaved"
    ERROR = "Error"

    def __init__(self):
        self.state = self.NONE

    def set_state(self, new_state):
        if new_state not in {
            self.NONE,
            self.SETPOINTS_GENERATED,
            self.PATH_GENERATED,
            self.TRAJECTORY_GENERATED,
            self.TRAJECTORY_SAVED,
            self.TRAJECTORY_SIMULATED,
            self.BEACON_FOUND,
            self.BEACON_EXTRACTED,
            self.BEACON_SAVED,
            self.ERROR,
        }:
            raise ValueError(f"Invalid state: {new_state}")
        self.state = new_state

    def get_state(self):
        return self.state
    
    def at_least(self, state):
        """
        Checks if the current state is at least the specified state.
        Args:
            state (str): The state to compare against.
        Returns:
            bool: True if the current state is at least the specified state, False otherwise.
        """
        if self.state == self.NONE:
            return False
        if self.state == state:
            return True
        if self.state == self.SETPOINTS_GENERATED and state in {self.PATH_GENERATED, self.TRAJECTORY_GENERATED, self.TRAJECTORY_SIMULATED, self.TRAJECTORY_SAVED}:
            return True
        if self.state == self.PATH_GENERATED and state in {self.SETPOINTS_GENERATED, self.TRAJECTORY_SIMULATED, self.TRAJECTORY_SAVED}:
            return True
        if self.state == self.TRAJECTORY_GENERATED and state in {self.TRAJECTORY_SIMULATED, self.TRAJECTORY_SAVED}:
            return True
        if self.state == self.TRAJECTORY_SAVED and state in {self.TRAJECTORY_SIMULATED}:
            return True
        if self.state == self.ERROR and state in {self.SETPOINTS_GENERATED, self.ERROR}:
            return True
        return False

class VelocityGeneration(TrajectoryGeneration):

    def __init__(
            self, 
            racetrack: str,
            curvature_threshold_in: float = 0.01,
            minimal_straight_length_in: int = 7,
            minimal_velocity_in: float = 10.0,
            initial_velocity_in: float = 10.0,
            time_mutation_step_in: float = 0.2,
            position_mutation_step_in: float = 0.2,
            num_cpus: int = 1,
            memory_efficient_in: bool = False,
            ):
        """
        Initializes the trajectory generation object for a given racetrack.
        This constructor loads the racetrack data from a CSV file, sets up track boundaries, 
        and initializes various parameters for trajectory generation, such as curvature thresholds, 
        velocity constraints, and mutation steps. 
        It also prepares internal state variables for further trajectory processing and visualization.
        Args:
            racetrack (str): Name of the racetrack to load (CSV file should exist in 'racetrack-database/tracks/').
            curvature_threshold_in (float, optional): Threshold for detecting curvature changes in the track. Defaults to 0.01.
            minimal_straight_length_in (int, optional): Minimum number of points to consider a segment as a straight. Defaults to 7.
            minimal_velocity_in (float, optional): Minimum allowed velocity along the trajectory. Defaults to 10.0.
            initial_velocity_in (float, optional): Initial velocity at the start of the trajectory. Defaults to 10.0.
            time_mutation_step_in (float, optional): Step size for time mutation during optimization. Defaults to 0.2.
            position_mutation_step_in (float, optional): Step size for position mutation during optimization. Defaults to 0.2.
        Raises:
            FileNotFoundError: If the specified racetrack CSV file does not exist.
        Returns:
            None
        """
        super().__init__(
            racetrack=racetrack,
            curvature_threshold_in=curvature_threshold_in,
            minimal_straight_length_in=minimal_straight_length_in,
            minimal_velocity_in=minimal_velocity_in,
            initial_velocity_in=initial_velocity_in,
            time_mutation_step_in=time_mutation_step_in,
            position_mutation_step_in=position_mutation_step_in,
            memory_efficient_in=memory_efficient_in
        )
        self.num_cpus = num_cpus
        self.state = [TrajectoryState()] * self.num_cpus

        self.setpoints = [[] * self.num_cpus]
        self.path = [[] * self.num_cpus]
        self.trajectory = [[] * self.num_cpus]
        self.simulation_results = [[] * self.num_cpus]
        self.laptime = [[] * self.num_cpus]
        self.rss = [[] * self.num_cpus]

        del self.is_path_generated
        del self.is_trajectory_generated
        del self.is_setpoints_generated
        del self.is_error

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

        self.setpoints = [[] * self.num_cpus]
        crl = self.centerline
        curvatures = self._curvature_of_centerline(crl)       

        turn_series = []
        brake_series = []

        for idx in range(len(curvatures)):

            if idx == 0:
                # First point
                first = vsp.Velocity_SetPoint(crl, 0.0, vsp.Velocity_SetPoint.SPEED) # Speed point
                [element.append(first) for element in self.setpoints] # Start point
                continue
            
            if (curvatures[idx] > self.curvature_threshold or curvatures[idx] < -self.curvature_threshold) and curvatures[idx - 1] * curvatures[idx] > 0:
                turn_series.append(idx)

                if len(brake_series) > self.minimal_straight_length:
                    speed_index = brake_series[len(brake_series) // 3]
                    brake_index = brake_series[len(brake_series) // 3 * 2]
                    speed_point = vsp.Velocity_SetPoint(crl, self._distance_of_centerline(speed_index), vsp.Velocity_SetPoint.SPEED) # Speed point
                    brake_point = vsp.Velocity_SetPoint(crl, self._distance_of_centerline(brake_index), vsp.Velocity_SetPoint.BRAKE) # Brake point
                    [element.append(speed_point) for element in self.setpoints] # Speed point
                    [element.append(brake_point) for element in self.setpoints] # Brake point

                brake_series.clear()

            else:
                if len(turn_series) > 2:
                    entry_point = vsp.Velocity_SetPoint(crl, self._distance_of_centerline(turn_series[0]), vsp.Velocity_SetPoint.ENTRY) # Entry point
                    [element.append(entry_point) for element in self.setpoints] # Entry point
                if len(turn_series) > 1:
                    # Add mid point                      
                    mid_index = turn_series[len(turn_series) // 2]
                    mid_point = vsp.Velocity_SetPoint(crl, self._distance_of_centerline(mid_index), vsp.Velocity_SetPoint.APEX) # Apex point
                    [element.append(mid_point) for element in self.setpoints] # Apex point
                if len(turn_series) > 2:
                    exit_point = vsp.Velocity_SetPoint(crl, self._distance_of_centerline(turn_series[-1]), vsp.Velocity_SetPoint.EXIT) # Exit point
                    [element.append(exit_point) for element in self.setpoints] # Exit point
                turn_series.clear()
                brake_series.append(idx)
        
        finish_point = vsp.Velocity_SetPoint(crl, self._distance_of_centerline(idx), vsp.Velocity_SetPoint.BRAKE) # Finish point
        [element.append(finish_point) for element in self.setpoints] # Finish point

        for every in self.setpoints:
            for each in every:
                each.set_velocity(self.minimal_velocity)

        for each in self.state:
            each.set_state(TrajectoryState.SETPOINTS_GENERATED)

    def generate_path(self, cpu_id: int = 0):
        """
        Generates a smooth path based on previously generated setpoints using spline interpolation.
        This function constructs a path by extracting the x and y coordinates from each setpoint.
        For setpoints that are not labeled as "Apex", it also includes additional directional subpoints
        to refine the path for speed and braking considerations. The path is then interpolated using
        a B-spline to create a smooth trajectory, which is stored in the `self.path` attribute.
        Raises:
            Exception: If setpoints have not been generated prior to calling this function.
        Arguments:
            None
        Returns:
            None: The generated path is stored in `self.path` and the flag `self.is_path_generated` is set to True.
        """

        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")
        
        for each in self.setpoints[cpu_id]:
            each.update()

        spline_setpoint_x = []
        spline_setpoint_y = []

        if not self.state[cpu_id].at_least(TrajectoryState.SETPOINTS_GENERATED):
            raise Exception("Setpoints must be generated before generating the path.")
        for each in self.setpoints[cpu_id]:
            spline_setpoint_x.append(each.get_position()[0])
            spline_setpoint_y.append(each.get_position()[1])
            if not each.description == "Apex":
                # Add the directional point for speed and brake setpoints
                spline_setpoint_x.append(each.get_subpoint()[0])
                spline_setpoint_y.append(each.get_subpoint()[1])
        
        tck, u = splprep([spline_setpoint_x, spline_setpoint_y], s=0)
        u_fine = np.linspace(0, 1, 5000)
        x_smooth, y_smooth = splev(u_fine, tck)
        self.path[cpu_id] = np.array([x_smooth, y_smooth])
        self.state[cpu_id].set_state(TrajectoryState.PATH_GENERATED)

    def plot_path(self, cpu_id: int = 0):
        """
        Plots the generated path, set points, and track borders for visualization.
        This function visualizes the generated path, set points, and the track's inner and outer borders using matplotlib.
        It optionally supports plotting simulation results if available. Each set point is annotated with its description.
        Args:
            None
        Returns:
            None
        Raises:
            Exception: If the path has not been generated before plotting.
        Notes:
            - The function expects that the path has already been generated (`self.is_path_generated` is True).
            - The following attributes are used:
                - self.path: Tuple or array-like of x and y coordinates of the path.
                - self.simulation_results: (Optional) List of simulation result objects with `x` and `y` attributes.
                - self.setpoints: List of set point objects with `get_position_x()`, `get_position_y()`, and `description`.
                - self.outer, self.inner: List or array-like of (x, y) coordinates for the outer and inner borders.
        """
        if not self.state[cpu_id].at_least(TrajectoryState.PATH_GENERATED):
            raise Exception("Path must be generated before plotting.")
        
        # Plot the path
        plt.plot(self.path[cpu_id][0], self.path[cpu_id][1], label="Path", color="blue")

        # Optionally plot the simulation result if available
        if False:
            x_plot = []
            y_plot = []
            for each in self.simulation_results:
                x_plot.append(each.x)
                y_plot.append(each.y)
            plt.plot(x_plot, y_plot, label="Simulation Result", color="purple", linewidth=2, alpha=0.7)

        # Plot set points
        setpoint_x = [sp.get_position()[0] for sp in self.setpoints[cpu_id]]
        setpoint_y = [sp.get_position()[1] for sp in self.setpoints[cpu_id]]
        plt.scatter(setpoint_x, setpoint_y, label="Set Points", color="orange", marker="*")
        # Annotate each set point with its type description
        for sp in self.setpoints[cpu_id]:
            plt.text(sp.get_position()[0], sp.get_position()[1], sp.description, fontsize=8, color="black", ha='center', va='center')

        # Plot inline and outline borders using self.outer and self.inner
        outer = np.array(self.outer)
        inner = np.array(self.inner)
        outer_x, outer_y = outer[:, 0], outer[:, 1]
        inner_x, inner_y = inner[:, 0], inner[:, 1]
        plt.plot(outer_x, outer_y, label="Outer Border", color="green", linestyle="--")
        plt.plot(inner_x, inner_y, label="Inner Border", color="red", linestyle="--")

        # Add labels and legend
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Path of Set Points")
        plt.legend()
        plt.grid(True)
        plt.axis("equal")

        # Show the plot
        plt.show()

    def resample_path_velocity_segment(self, segment: np.ndarray, velocity: float, previous_velocity: float, last_point: np.ndarray) -> np.ndarray:
        """
        Resample a given path segment to match a specified duration and initial velocity.
        This function adjusts the sampling of a path segment such that the resulting
        path adheres to a desired duration and initial velocity, while maintaining
        smooth transitions between points.
        Args:
            segment (np.ndarray): A 2D array of shape (N, D) representing the path segment,
                                  where N is the number of points and D is the dimensionality
                                  of each point.
            duration (float): The desired duration for traversing the path segment (in seconds).
            initial_velocity (float): The initial velocity at the start of the path segment.
        Returns:
            tuple:
                - np.ndarray: A 2D array of shape (M, D) representing the resampled path segment,
                              where M is the number of resampled points.
                - float: The final velocity at the end of the path segment.
        Notes:
            - The function computes the cumulative arc length of the input segment and uses
              kinematic equations to determine the desired arc lengths at each resampled point.
            - Linear interpolation is performed between points in the original segment to
              compute the resampled points.
            - The `self.frequency` attribute is used to determine the number of samples
              based on the desired duration.
        """
        # Compute cumulative arc length
        deltas = np.diff(segment, axis=0)
        segment_lengths = np.linalg.norm(deltas, axis=1)
        arc_lengths = np.insert(np.cumsum(segment_lengths), 0, 0)
        last_point_correction = np.linalg.norm(segment[0] - last_point)
        arc_lengths += last_point_correction  # Adjust arc lengths to account for the last point correction

        total_length = arc_lengths[-1]

        acceleration = (velocity ** 2 - previous_velocity ** 2) / (2 * total_length)
        duration = (velocity - previous_velocity) / acceleration if acceleration != 0 else total_length / velocity
        num_samples = int(duration * self.frequency)

        desired_lengths = []
        for i in range(num_samples):
            instant_length = previous_velocity * i / self.frequency + 0.5 * acceleration * (i / self.frequency) ** 2
            desired_lengths.append(instant_length)

        resampled = []  # Start with the last point of the segment
        j = 1
        for dl in desired_lengths[1:]:
            # Advance until arc_lengths[j] > dl
            while j < len(arc_lengths) and arc_lengths[j] < dl:
                j += 1
            if j >= len(segment):
                break  # No more points to sample, exit the loop

            # Interpolate between segment[j-1] and segment[j]
            t = (dl - arc_lengths[j-1]) / (arc_lengths[j] - arc_lengths[j-1] + 1e-8)
            p = (1 - t) * segment[j-1] + t * segment[j]
            resampled.append(p)
        
        return np.array(resampled)

    def generate_trajectory(self, cpu_id: int = 0):
        """
        Generates a trajectory by matching setpoints to the closest points on a pre-generated path,
        resampling the path segments between setpoints according to their timestamps and initial velocity,
        and concatenating the resulting segments into a continuous trajectory.
        Description:
            This method first checks if the path has been generated. It then matches each setpoint to the
            closest index on the path. For each consecutive pair of matched setpoints, it extracts the
            corresponding path segment and resamples it based on the time duration and current velocity.
            The resampled segments are concatenated to form the final trajectory, which is stored in
            `self.trajectory`. The method also updates the trajectory generation status flag.
        Arguments:
            None
        Returns:
            None
        Raises:
            Exception: If the path has not been generated before calling this method.
        """

        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")

        if not self.state[cpu_id].at_least(TrajectoryState.PATH_GENERATED):
            raise Exception("Path must be generated before generating the trajectory.")

        # Match setpoints to closest indices on the path
        matched_indices = []
        for each in self.setpoints[cpu_id]:
            position = each.get_position()
            distances = np.linalg.norm(self.path[cpu_id].T - position, axis=1)
            matched_index = np.argmin(distances)
            matched_indices.append(matched_index)

        result = []  # Start with the first setpoint position
        last_point = self.setpoints[cpu_id][0].get_position()
        previous_velocity = self.initial_velocity

        for i in range(len(matched_indices) - 1):
            idx_start = int(matched_indices[i])
            idx_end = int(matched_indices[i + 1])

            segment = self.path[cpu_id].T[idx_start:idx_end+1]

            velocity = self.setpoints[cpu_id][i+1].get_velocity()
            
            resampled_segment = self.resample_path_velocity_segment(segment, velocity, previous_velocity, last_point)
            previous_velocity = velocity  # Update previous velocity for the next segment
            last_point = resampled_segment[-1]  # Update last point for the next segment
            result.append(resampled_segment)

        # Add final setpoint to close path
        result.append(self.path[cpu_id].T[matched_indices[-1]][None, :])

        self.trajectory[cpu_id] = np.vstack(result)
        self.laptime[cpu_id] = float(len(self.trajectory[cpu_id])) / self.frequency
        self.state[cpu_id].set_state(TrajectoryState.TRAJECTORY_GENERATED)

    def trajectory_generate(self, parameters_in: dict = {}, cpu_id: int = 0):
        """
        Updates the trajectory by generating a new path and trajectory, saving it, and calculating the lap time.
        This method performs the following steps:
          1. Generates a new path using `generate_path()`.
          2. Generates a trajectory based on the path using `generate_trajectory()`.
          3. Saves the generated trajectory using `save_trajectory()`.
          4. Calculates the lap time as the length of the trajectory divided by the frequency.
        Args:
            None
        Returns:
            float: The calculated lap time based on the generated trajectory and frequency.
        """

        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")

        self.generate_path(cpu_id)
        self.generate_trajectory(cpu_id)
        self.save_trajectory(cpu_id)
        value = self.run_simulation(cpu_id=cpu_id, parameters_in=parameters_in)
        return value
    
    def telemetry_generation(self, parameters_in: dict = {}, cpu_id: int = 0):
        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")
        self.generate_path(cpu_id=cpu_id)
        self.generate_trajectory(cpu_id=cpu_id)
        self.save_trajectory(cpu_id=cpu_id, force_simulation=True)
        parameters_in.update({"force_simulation": True})
        self.run_simulation(cpu_id=cpu_id, parameters_in=parameters_in)
        self.visualization(cpu_id=cpu_id)

        if not self.state[cpu_id].at_least(TrajectoryState.TRAJECTORY_SIMULATED):
            raise Exception("Trajectory must be simulated before telemetry generation.")

        velocity_list = [res.speed for res in self.simulation_results[cpu_id]]
        steering_list = [res.steering for res in self.simulation_actions]
        throttle_list = [res.throttle if res.throttle > 0 else 0 for res in self.simulation_actions]
        brake_list = [-res.throttle if res.throttle < 0 else 0 for res in self.simulation_actions]
        time = np.arange(len(velocity_list)) / 100.0  # 100Hz sampling

        fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

        axs[0].plot(time, velocity_list, label='Velocity')
        axs[0].set_ylabel('Velocity [m/s]')
        axs[0].legend()
        axs[0].grid(True)

        axs[1].plot(time, steering_list, label='Steering', color='orange')
        axs[1].set_ylabel('Steering [rad]')
        axs[1].legend()
        axs[1].grid(True)

        axs[2].plot(time, throttle_list, label='Throttle', color='green')
        axs[2].set_ylabel('Throttle')
        axs[2].legend()
        axs[2].grid(True)

        axs[3].plot(time, brake_list, label='Brake', color='red')
        axs[3].set_ylabel('Brake')
        axs[3].set_xlabel('Time [s]')
        axs[3].legend()
        axs[3].grid(True)

        plt.tight_layout()
        filename = os.path.join("img", self.track_name + "_" + str(cpu_id) + "_telemetry.pdf")
        plt.savefig(filename)


    def save_trajectory(self, cpu_id: int = 0, force_simulation: bool = False):
        """
        Saves the given trajectory to a CSV file with a unique filename based on its hash.
        The function computes a hash of the trajectory, encodes it, and uses it to generate a unique filename.
        The trajectory is then saved as a tab-delimited CSV file in the specified output folder.
        If the output folder does not exist, it is created.
        Args:
            trajectory (list): A list of trajectory data, where each element represents a row to be written to the CSV file.
        Returns:
            None
        """

        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")
        
        if not self.state[cpu_id].at_least(TrajectoryState.TRAJECTORY_GENERATED):
            raise Exception("Trajectory must be generated before saving.")

        self.hash = base64.b64encode(hashlib.md5(
            str(self.trajectory[cpu_id]).encode()).digest()).replace(b'=', b'a').replace(b'/', b'a').decode()
        
        os.makedirs(self.output_folder, exist_ok=True)
        beacon_file = os.path.join(self.output_folder, self.track_name+self.hash+".txt")

        if self.memory_efficient and os.path.exists(beacon_file) and not force_simulation:
            print("Beacon file founded, skipping trajectory saving.")
            self.state[cpu_id].set_state(TrajectoryState.BEACON_FOUND)
        else:
            output_file = os.path.join(self.output_folder, self.track_name+self.hash+".csv")
            with open(output_file, mode='w', newline='') as csv_file:
                csv_writer = csv.writer(csv_file, delimiter='\t')
                csv_writer.writerows(self.trajectory[cpu_id])
            print(f"Trajectory saved to {output_file}")
            self.state[cpu_id].set_state(TrajectoryState.TRAJECTORY_SAVED)

    def is_trajectory_on_the_track(self, cpu_id: int = 0) -> bool:
        """
        Checks whether the trajectory generated by the simulation stays within the track boundaries.
        This function iterates through the simulation results and verifies that each point of the trajectory
        lies within the area defined by the outer and inner polygons of the track. If any point is found to be
        outside the valid track area (either outside both polygons or inside both polygons), the function returns False.
        If all points are valid, it returns True.
        Returns:
            bool: True if the entire trajectory stays within the track boundaries, False otherwise.
        """
        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")
        outer_poly = Polygon(self.outer)
        inner_poly = Polygon(self.inner)   
        list_before_falure = [] 
        for each in self.simulation_results[cpu_id]:
            list_before_falure.append(each)
            point = Point(each.x, each.y)
            outer_res = outer_poly.contains(point)
            inner_res = inner_poly.contains(point)
            if (inner_res and outer_res) or ((not inner_res) and (not outer_res)):
                return False
        return True

    def run_simulation(self, parameters_in: dict = {}, cpu_id: int = 0):
        """
        Runs a trajectory tracking simulation using the DeePC (Data-enabled Predictive Control) algorithm.
        This function initializes simulation parameters, updates them with any user-provided values,
        and executes the DeePC-based trajectory tracking. The results, including simulation outputs,
        actions, and status flags, are stored as attributes of the class instance.
        Args:
            parameters_in (dict, optional): Dictionary of parameters to override the default simulation settings.
                Supported keys include:
                    - "Q": List of state weighting factors for the cost function.
                    - "R": List of control weighting factors for the cost function.
                    - "prediction_horizon": Integer specifying the prediction horizon.
                    - "algorithm": String specifying the algorithm to use (default: "deepc").
                    - "save_folder": Path to the folder where results will be saved.
                    - "lambda_g": Regularization parameter for DeePC.
                    - "lambda_y": List of regularization parameters for output.
                    - "N": Integer specifying the number of simulation steps.
                    - "max_tracking_error": Maximum allowed tracking error.
                    - "pacejka_D": Pacejka tire model parameter.
                    - "track": Path to the track file.
                    - "track_upper_bound": Upper bound for the track.
        Returns:
            None. The results of the simulation are stored in the following instance attributes:
                - self.simulation_results: The output of the trajectory tracking simulation.
                - self.simulation_actions: The actions taken during the simulation (if available).
                - self.rss: The RSS (Residual Sum of Squares) or related metric from the simulation.
                - self.is_error: Boolean flag indicating if an error occurred during the simulation.
        """

        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")
        
        if self.state[cpu_id].get_state() == TrajectoryState.BEACON_FOUND:
            beacon_file = os.path.join(self.output_folder, self.track_name+self.hash+".txt")
            if os.path.exists(beacon_file):
                with open(beacon_file, "r") as f:
                    value = float(f.read().strip())
                    print(f"Simulation skipped, returning value from beacon file: {value}")
                    self.state[cpu_id].set_state(TrajectoryState.BEACON_EXTRACTED)
                    return value
            else:
                raise Exception("Beacon file does not exist on disk. Please check the output folder.")


        if not self.state[cpu_id].at_least(TrajectoryState.TRAJECTORY_SAVED):
            raise Exception("Trajectory must be saved before running the simulation.")

        N = 500
        parameters = {
            "Q": [1, 1, 1, 100],
            "R": [0.0, 0.0],
            "prediction_horizon": 16,
            "algorithm": "deepc",
            "save_folder": self.output_folder,
            "lambda_g": 10.0 * float(N) / 100.0,
            "lambda_y": [2e2] * 4,
            "N": N,
            "max_tracking_error": 50.0,
            "pacejka_D": 1.6,
            "track": self.track_name+self.hash+".csv",
            "track_upper_bound": 100.0,
        }
        parameters.update(parameters_in)
        obj = deepc_tracking.DEEPC_Tracking(parameters)
        self.simulation_results[cpu_id] = obj.trajectory_tracking()
        if hasattr(obj, 'result_action') and parameters_in.get("force_simulation", False):
            self.simulation_actions = obj.result_action.copy()
        self.rss[cpu_id] = obj.rss
        is_error = obj.state.is_error()
        car_is_on_track = self.is_trajectory_on_the_track(cpu_id)
        if is_error or not car_is_on_track:
            returned_value = -1e8
        else:
            returned_value = self.laptime
        self.state[cpu_id].set_state(TrajectoryState.TRAJECTORY_SIMULATED)

        if self.memory_efficient:
            output_file = os.path.join(self.output_folder, self.track_name+self.hash+".csv")
            os.remove(output_file)
            deepc_file = obj.get_file_name()
            os.remove(deepc_file+".json")
            os.remove(deepc_file+".npy")
            with open(beacon_file, "w") as f:
                f.write(str(returned_value))
            self.state[cpu_id].set_state(TrajectoryState.BEACON_SAVED)

        return returned_value
    
    def visualization(self, cpu_id: int = 0):
        """
        Visualizes the learning process by generating a GIF of the agent's trajectories.
        This function sorts the `visualization_list` based on specific criteria, sets up visualization parameters,
        and uses a graphing utility to plot the outer and inner landscapes of the track. It then iterates through
        the stored trajectories, assigning each a unique color and label, and adds them to the visualization.
        Finally, it compresses the visualization and generates an animated GIF representing the learning progress.
        Args:
            self: The instance of the class containing attributes such as `visualization_list`, `track_name`,
                  `outer`, and `inner`.
        Returns:
            None. The function saves the generated GIF to the "img" directory with the track name as the filename.
        """

        if cpu_id > self.num_cpus:
            raise ValueError(f"Invalid CPU ID. Must be less than number of cores.")
        visual_params = {
            "name": self.track_name,
            "xwin": 225,
            "ywin": 100,
            "vehicle_length": 5,
            "vehicle_width": 2,
        }

        os.makedirs("img", exist_ok=True)
        visual = graph.graph_swarm(visual_params)
        visual.add_landscape(self.outer, "--")
        visual.add_landscape(self.inner, "--")
        visual.add_landscape(self.trajectory[cpu_id], "--")

        color = plt.cm.viridis(0.0)
        color = matplotlib.colors.to_hex(color)
        visual.add_state_path(self.simulation_results[cpu_id], color, 0)

        visual.compression(10)
        visual.generate_gif(name="img/"+self.track_name+".gif")
   
    def mutation_shift_fixed(self, number, random_number: float, perpendicular=True):
        """
        Applies a fixed mutation shift to a setpoint in either the perpendicular or directional direction.
        This function mutates the position of a setpoint in the trajectory by either shifting it orthogonally (perpendicular to the path)
        or along the direction of the path, based on the provided parameters. The amount of shift is determined by a random number and
        mutation step size. After applying the shift, the setpoint's shifted position is updated.
        Args:
            number (int): Index of the setpoint to mutate in the setpoints list.
            random_number (float): A random value in the range [0, 1] used to determine the magnitude and direction of the shift.
            perpendicular (bool, optional): If True, applies a perpendicular (orthogonal) shift; if False, applies a directional shift. Defaults to True.
        Returns:
            None
        """
        if perpendicular:
            self.setpoints[number].orthogonalshift = (random_number * self.orthogonalshift_max * 2 - self.orthogonalshift_max) * self.position_mutation_step
        else:
            if number > 0:
                lower = self.setpoints[number-1].disntance_from_start
            else:
                lower = 0.0
            if number < len(self.setpoints) - 1:
                upper = self.setpoints[number+1].disntance_from_start
            else:
                upper = self.setpoints[number].disntance_from_start
            absolute_shift = self.position_mutation_step * random_number * (upper - lower) + lower
            relative_shift = absolute_shift - self.setpoints[number].disntance_from_start
            self.setpoints[number].directionalshift = relative_shift
        self.setpoints[number].update_shifted_position()

    def mutation_shift_random_walk(self, number, random_number: float, perpendicular=True):
        """
        Applies a random walk mutation to the shift of a setpoint, modifying its orthogonal shift.
        This function perturbs the orthogonal shift of a specified setpoint by a random amount, simulating a mutation step in trajectory generation. The shift is calculated based on a random number and the maximum allowed orthogonal shift. Only perpendicular (orthogonal) mutations are currently supported.
        Args:
            number (int): Index of the setpoint in the setpoints list to mutate.
            random_number (float): A random float in [0, 1) used to determine the magnitude and direction of the shift.
            perpendicular (bool, optional): If True, applies a perpendicular (orthogonal) shift. If False, raises NotImplementedError. Default is True.
        Returns:
            None
        """
        if perpendicular:
            shift = random_number * self.orthogonalshift_max * 2 - self.orthogonalshift_max
            self.setpoints[number].orthogonalshift += shift * self.position_mutation_step
        else:
            raise NotImplementedError("Non-perpendicular shift mutation is not implemented.")
        self.setpoints[number].update_shifted_position()

    def mutation_timestamp_random_walk(self, number, random_number: float):
        """
        Mutates the timestamp of a setpoint using a random walk approach.
        This function adjusts the timestamp of a specified setpoint (except the first one)
        by adding a step determined by a random number, the setpoint's maximum timestamp,
        and a predefined mutation step size. This is typically used in trajectory generation
        algorithms to introduce variability or noise into the timing of setpoints.
        Args:
            number (int): The index of the setpoint to mutate. Must not be 0, as the first setpoint's timestamp cannot be mutated.
            random_number (float): A random float value (typically in the range [0, 1]) used to scale the mutation step.
        Raises:
            ValueError: If attempting to mutate the timestamp of the first setpoint (number == 0).
        Returns:
            None
        """
        if number == 0:
            raise ValueError("Cannot mutate the timestamp of the first setpoint (initial velocity).")
        else:
            step = random_number * self.setpoints[number].max_timestamp
            self.setpoints[number].timestamp += step*self.time_mutation_step

    def mutation_timestamp_fixed(self, number, random_number: float):
        """
        Mutates the timestamp of a setpoint at the specified index, except for the first setpoint.
        This function updates the `timestamp` attribute of the setpoint at the given `number` index
        by applying a mutation based on a random factor and a predefined mutation step. The mutation
        is constrained by the setpoint's `max_timestamp`. The first setpoint (index 0) cannot be mutated,
        and attempting to do so will raise a ValueError.
        Args:
            number (int): The index of the setpoint whose timestamp is to be mutated. Must not be 0.
            random_number (float): A random float value (typically in [0, 1]) used to scale the mutation.
        Returns:
            None
        Raises:
            ValueError: If attempting to mutate the timestamp of the first setpoint (index 0).
        """
        if number == 0:
            raise ValueError("Cannot mutate the timestamp of the first setpoint (initial velocity).")
        else:
            self.setpoints[number].timestamp = (1.0 - (random_number * self.time_mutation_step)) * self.setpoints[number].max_timestamp

    def compute_advance_timestamp(self, parameters_in: dict = {}, up_to_setpoint: int = -1):
        """
        Computes and updates the timestamps of all setpoints based on their distances from the start.
        This method iterates through the setpoints and calculates the timestamp for each setpoint
        based on its distance from the start and a predefined minimal velocity. The first setpoint
        is assigned a timestamp of 0.0, while subsequent setpoints are assigned timestamps that
        ensure a consistent progression along the trajectory.
        Args:
            None
        Returns:
            None
        """
        self.trajectory_update()
        previous_result = self.run_simulation(parameters_in)
        if previous_result < 0.0:
            raise ValueError("Simulation failed, cannot compute advance timestamp.")
        
        for i in range(1, len(self.setpoints[:up_to_setpoint])):
            print(f"Computing advance timestamp for setpoint {i}...")
            new_result = previous_result
            while new_result <= previous_result and new_result > 0.0:
                previous_result = new_result
                self.setpoints[i].timestamp -= 0.1
                self.trajectory_update()
                new_result = self.run_simulation(parameters_in)
            self.setpoints[i].timestamp += 0.1  # Rollback to the last successful timestamp
        print("Advance timestamp computed successfully.")
        for i in range(1, len(self.setpoints[:up_to_setpoint])):
            print(f"Setpoint {i} timestamp: {self.setpoints[i].timestamp}")


