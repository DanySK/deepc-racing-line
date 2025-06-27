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
import source.universal_setpoint as usp
import copy

class TrajectoryGeneration:

    def __init__(
            self, 
            racetrack: str,
            curvature_threshold_in: float = 0.01,
            minimal_straight_length_in: int = 7,
            minimal_velocity_in: float = 10.0,
            initial_velocity_in: float = 10.0,
            time_mutation_step_in: float = 0.2,
            position_mutation_step_in: float = 0.2,
            ):
        """
        Initializes the learning engine with the specified racetrack.
        Args:
            racetrack (str): The name of the racetrack to be loaded.
        Attributes:
            visualization_list (list): A list to store visualization data.
            track_name (str): The name of the racetrack.
            output_folder (str): The folder where results for the racetrack will be stored.
            centerline (list): A list of points representing the centerline of the racetrack.
            outer (list): A list of points representing the outer boundary of the racetrack.
            inner (list): A list of points representing the inner boundary of the racetrack.
        Raises:
            FileNotFoundError: If the racetrack file does not exist.
        The method reads the racetrack data from a CSV file, extracts the centerline
        and boundary widths, and computes the outer and inner track boundaries.
        """
        self.visualization_list = []
        self.track_name = racetrack
        self.output_folder = "results_" + self.track_name + "Gens" + "_PYGAD"
        file = f'racetrack-database/tracks/{self.track_name}.csv'
        if not os.path.isfile(file):
            raise FileNotFoundError(f"File {file} not found.")
        
        w_right = []
        w_left = []
        self.centerline = []

        with open(file, mode='r') as csv_file:
            csv_reader = csv.reader(csv_file)
            next(csv_reader)  # Skip the header row
            for row in csv_reader:
                self.centerline.append([float(row[0]), float(row[1])])
                w_right.append(float(row[2]))
                w_left.append(float(row[3]))
        
        self.outer, self.inner = self.compute_track_boundaries(self.centerline, w_left, w_right)

        self.setpoints = []
        self.curvature_threshold = curvature_threshold_in
        self.minimal_straight_length = minimal_straight_length_in
        self.minimal_velocity = minimal_velocity_in
        self.initial_velocity = initial_velocity_in
        self.time_mutation_step = time_mutation_step_in
        self.position_mutation_step = position_mutation_step_in

        self.frequency = 100.0
        self.laptime = 0.0
        self.orthogonalshift_max = 10.0
        self.is_setpoints_generated = False
        self.is_path_generated = False
        self.is_trajectory_generated = False
        self.is_error = False

    def compute_track_boundaries(self, centerline, left_widths, right_widths):
        """
        Computes the inner and outer boundaries of a track based on the centerline 
        and the widths to the left and right of the centerline.
        Parameters:
            centerline (array-like): A 2D array or list of shape (n, 2) representing 
                                     the coordinates of the track's centerline.
            left_widths (array-like): A 1D array or list of length n representing 
                                      the distances from the centerline to the left boundary.
            right_widths (array-like): A 1D array or list of length n representing 
                                       the distances from the centerline to the right boundary.
        Returns:
            tuple: A tuple containing two 2D numpy arrays:
                - inner_boundary: The coordinates of the inner (right) boundary.
                - outer_boundary: The coordinates of the outer (left) boundary.
        """

        centerline = np.array(centerline)
        left_widths = np.array(left_widths)
        right_widths = np.array(right_widths)

        # Compute tangents
        tangents = np.gradient(centerline, axis=0)
        tangents = tangents / np.linalg.norm(tangents, axis=1)[:, np.newaxis]

        # Compute normals (rotate tangents 90 degrees counterclockwise)
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

        # Outer (left) and inner (right) boundaries
        outer_boundary = centerline + (normals * left_widths[:, np.newaxis])
        inner_boundary = centerline - (normals * right_widths[:, np.newaxis])

        return inner_boundary, outer_boundary
    
    def curvature_of_centerline(self, centerline):
        """
        Calculate the curvature of a given centerline.
        This function computes the curvature at each segment of a centerline, which is represented
        as a list of 2D points. The curvature is calculated based on the change in heading angle
        between consecutive segments, normalized by the segment length. The function ensures that
        the heading angle differences are adjusted to account for angle wrapping.
        Parameters:
            centerline (list of tuples): A list of 2D points (x, y) representing the centerline.
        Returns:
            list of float: A list of curvature values for each segment of the centerline. The first
            and last curvature values are set to 0.
        """

        
        # Compute heading angles
        headings = []
        curvatures = []
        curvatures.append(0)
        for i in range(1, len(centerline)):
            dx = centerline[i][0] - centerline[i - 1][0]
            dy = centerline[i][1] - centerline[i - 1][1]
            heading = np.arctan2(dy, dx)
            headings.append(heading)

        for i in range(1, len(headings)):
            delta_heading = headings[i] - headings[i - 1]
            segment_length = np.sqrt((centerline[i][0] - centerline[i - 1][0])**2 + 
                          (centerline[i][1] - centerline[i - 1][1])**2)
            if delta_heading > 2 * 0.9 * np.pi:
                delta_heading -= 2 * np.pi
            if delta_heading < -2 * 0.9 * np.pi:
                delta_heading += 2 * np.pi
            curvature = delta_heading / segment_length if segment_length != 0 else 0            
            curvatures.append(curvature)
        curvatures.append(0)

        return curvatures
     
    def is_trajectory_on_the_track(self):
        """
        Checks if the trajectory of the simulation results stays within the track boundaries.
        The method verifies whether the points in `self.simulation_results` are within the 
        boundaries defined by `self.outer` (outer boundary) and `self.inner` (inner boundary). 
        If a point is found outside the outer boundary or inside the inner boundary, the 
        simulation results are truncated up to the point of failure, and the method returns False.
        Returns:
            bool: True if the trajectory stays within the track boundaries, False otherwise.
        """

        if self.is_error:
            return False
        outer_poly = Polygon(self.outer)
        inner_poly = Polygon(self.inner)   
        list_before_falure = [] 
        for each in self.simulation_results:
            list_before_falure.append(each)
            point = Point(each.x, each.y)
            outer_res = outer_poly.contains(point)
            inner_res = inner_poly.contains(point)
            if (inner_res and outer_res) or ((not inner_res) and (not outer_res)):
                #self.simulation_results = list_before_falure
                return False
        return True
    
    def add_visualization_list(self, is_trajectory_on_the_track: bool):
        """
        Adds a tuple containing visualization data to the visualization list.
        Args:
            is_trajectory_on_the_track (bool): Indicates whether the trajectory is on the track.
        The tuple added to the visualization list contains:
            - is_trajectory_on_the_track (bool): The provided argument indicating if the trajectory is on the track.
            - simulation_time (float): The simulation time calculated as the length of simulation results divided by 100.0.
            - simulation_results (list): The current simulation results.
        """

        simulation_time = float(len(self.simulation_results))/100.0
        self.visualization_list.append((is_trajectory_on_the_track, simulation_time, self.simulation_results))

    def learning_visualization(self):
        """
        Visualizes the learning process by generating a GIF of state paths.
        This method sorts the visualization list based on specific criteria, 
        initializes visualization parameters, and creates a graphical 
        representation of the learning process. It saves the generated 
        visualization as a GIF in the "img" directory.
        Steps:
        1. Sorts the `visualization_list` based on a custom sorting key.
        2. Initializes visualization parameters such as window size and vehicle dimensions.
        3. Creates a graphical representation of the landscape and state paths.
        4. Compresses the visualization and generates a GIF.
        Parameters:
            None
        Returns:
            None
        """

        self.visualization_list.sort(
            key=lambda x: (not x[0], x[0] and -x[1] or x[1])
        )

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

        for idx, each in enumerate(self.visualization_list):
            color = plt.cm.viridis(idx / len(self.visualization_list))
            color = matplotlib.colors.to_hex(color)
            visual.add_state_path(each[2], color, 5*idx, f"Try {idx}")

        visual.compression(10)
        visual.generate_gif(name="img/"+self.track_name+".gif")

    def generate_path(self):
        """
        Generates a smooth path based on the setpoints using spline interpolation.
        This method uses the setpoints to create a smooth path by interpolating 
        their positions with a spline. If the setpoints have not been generated 
        prior to calling this method, an exception is raised. The generated path 
        is stored as a numpy array in the `self.path` attribute.
        Raises:
            Exception: If setpoints have not been generated before calling this method.
        Attributes:
            self.path (np.ndarray): A 2D numpy array containing the x and y coordinates 
                                    of the generated smooth path.
            self.is_path_generated (bool): Set to True after the path is successfully generated.
        """

        spline_setpoint_x = []
        spline_setpoint_y = []

        if self.is_setpoints_generated == False:
            raise Exception("Setpoints must be generated before generating the path.")
        for each in self.setpoints:
            spline_setpoint_x.append(each.get_position_x())
            spline_setpoint_y.append(each.get_position_y())
            if not each.description == "Apex":
                # Add the directional point for speed and brake setpoints
                spline_setpoint_x.append(each.get_directional_subpoint_x())
                spline_setpoint_y.append(each.get_directional_subpoint_y())
        
        tck, u = splprep([spline_setpoint_x, spline_setpoint_y], s=0)
        u_fine = np.linspace(0, 1, 5000)
        x_smooth, y_smooth = splev(u_fine, tck)
        self.path = np.array([x_smooth, y_smooth])
        self.is_path_generated = True

    def plot_path(self):
        """
        Plots the generated path along with set points, borders, and annotations.
        This method visualizes the path, set points, and the inner and outer borders
        of the area. It raises an exception if the path has not been generated prior
        to calling this method.
        Raises:
            Exception: If the path has not been generated (`self.is_path_generated` is False).
        The plot includes:
            - The path, displayed as a blue line.
            - Set points, displayed as orange star markers, annotated with their descriptions.
            - Outer and inner borders, displayed as green and red dashed lines, respectively.
        The plot is labeled with axes titles, a legend, and a grid, and it ensures
        equal scaling for both axes.
        Note:
            This method uses the `matplotlib.pyplot` library for plotting.
        """
        
        if self.is_path_generated == False:
            raise Exception("Path must be generated before plotting.")
        
        # Plot the path
        plt.plot(self.path[0], self.path[1], label="Path", color="blue")

        # Optionally plot the simulation result if available
        if False:
            x_plot = []
            y_plot = []
            for each in self.simulation_results:
                x_plot.append(each.x)
                y_plot.append(each.y)
            plt.plot(x_plot, y_plot, label="Simulation Result", color="purple", linewidth=2, alpha=0.7)

        # Plot set points
        setpoint_x = [sp.get_position_x() for sp in self.setpoints]
        setpoint_y = [sp.get_position_y() for sp in self.setpoints]
        plt.scatter(setpoint_x, setpoint_y, label="Set Points", color="orange", marker="*")
        # Annotate each set point with its type description
        for sp in self.setpoints:
            plt.text(sp.get_position_x(), sp.get_position_y(), sp.description, fontsize=8, color="black", ha='center', va='center')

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

    def resample_path_segment(self, segment: np.ndarray, duration: float, initial_velocity: float) -> np.ndarray:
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

        total_length = arc_lengths[-1]

        acceleration = 2.0 * (total_length - initial_velocity * duration) / (duration ** 2)
        final_velocity = initial_velocity + acceleration * duration
        num_samples = int(duration * self.frequency)

        desired_lengths = []
        for i in range(num_samples):
            instant_length = initial_velocity * i / self.frequency + 0.5 * acceleration * (i / self.frequency) ** 2
            desired_lengths.append(instant_length)

        resampled = [segment[0]]
        j = 1
        for dl in desired_lengths[1:]:
            # Advance until arc_lengths[j] > dl
            while j < len(arc_lengths) and arc_lengths[j] < dl:
                j += 1
            if j >= len(segment):
                resampled.append(segment[-1])
                continue

            # Interpolate between segment[j-1] and segment[j]
            t = (dl - arc_lengths[j-1]) / (arc_lengths[j] - arc_lengths[j-1] + 1e-8)
            p = (1 - t) * segment[j-1] + t * segment[j]
            resampled.append(p)
        
        return np.array(resampled), final_velocity

    def generate_trajectory(self):
        """
        Generate points along a nonlinear path using X-Y setpoints with time delays, sampled at constant velocity.
        
        Args:
            path (np.ndarray): Nx2 or Nx3 array of path points.
            setpoints_xy (list): List of X-Y (or X-Y-Z) coordinates marking waypoints.
            delays (list): List of time durations (s) between setpoints.
            frequency (float): Desired output frequency (Hz), default is 100.

        Returns:
            np.ndarray: Resampled path at constant velocity between setpoints.
        """

        if self.is_path_generated == False:
            raise Exception("Path must be generated before generating the trajectory.")

        # Match setpoints to closest indices on the path
        matched_indices = []
        for each in self.setpoints:
            position = each.get_nd_position()
            distances = np.linalg.norm(self.path.T - position, axis=1)
            matched_index = np.argmin(distances)
            matched_indices.append(matched_index)

        result = []

        instant_velocity = self.initial_velocity

        for i in range(len(matched_indices) - 1):
            idx_start = int(matched_indices[i])
            idx_end = int(matched_indices[i + 1])

            segment = self.path.T[idx_start:idx_end+1]

            duration = self.setpoints[i+1].timestamp
            
            resampled_segment, instant_velocity = self.resample_path_segment(segment, duration, instant_velocity)
            result.append(resampled_segment)

        # Add final setpoint to close path
        result.append(self.path.T[matched_indices[-1]][None, :])

        self.trajectory = np.vstack(result)
        self.is_trajectory_generated = True

    def trajectory_update(self):
        """
        Updates the trajectory by generating a new path, creating a trajectory based on the path,
        saving the trajectory, and returning the trajectory length as a scaled float.
        This method performs the following steps:
        1. Generates a new path using `generate_path`.
        2. Creates a trajectory based on the generated path using `generate_trajectory`.
        3. Saves the generated trajectory using `save_trajectory`.
        4. Returns the length of the trajectory divided by 100.0 as a float.
        Returns:
            float: The length of the trajectory divided by 100.0.
        """

        self.generate_path()
        self.generate_trajectory()
        self.save_trajectory(self.trajectory)
        self.laptime = float(len(self.trajectory))/self.frequency
        return self.laptime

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

    def save_trajectory(self, trajectory):

        self.hash = base64.b64encode(hashlib.md5(
            str(trajectory).encode()).digest()).replace(b'=', b'a').replace(b'/', b'a').decode()
        
        os.makedirs(self.output_folder, exist_ok=True)
        output_file = os.path.join(self.output_folder, self.track_name+self.hash+".csv")

        with open(output_file, mode='w', newline='') as csv_file:
            csv_writer = csv.writer(csv_file, delimiter='\t')
            csv_writer.writerows(trajectory)

        print(f"Trajectory saved to {output_file}")

    def run_simulation(self, parameters_in: dict = {}):
        """
        Runs a simulation for trajectory tracking using the DEEPC algorithm.
        Parameters:
            track_upper_bound (float, optional): The upper bound for the track. Defaults to 100.0.
            max_tracking_error (float, optional): The maximum allowable tracking error. Defaults to 10.0.
        Attributes:
            self.is_error (bool): Indicates whether an error occurred during the simulation.
            self.simulation_results (object): The results of the trajectory tracking simulation.
        Notes:
            - The simulation uses the DEEPC (Data-Enabled Predictive Control) algorithm.
            - Parameters such as prediction horizon, weighting matrices (Q, R), and regularization terms
                (lambda_g, lambda_y) are predefined within the method.
            - The track file is dynamically generated using the track name and a hash value.
        """                
        N = 100
        parameters = {
            "Q": [1, 1, 1, 100],
            "R": [0.0, 0.0],
            "prediction_horizon": 8,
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
        self.simulation_results = obj.trajectory_tracking()
        if hasattr(obj, 'result_action'):
            self.simulation_actions = obj.result_action.copy()
        self.rss = obj.rss
        self.is_error = obj.state.is_error()
   
    def mutation_shift_fixed(self, number, random_number: float, perpendicular=True):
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
        if perpendicular:
            shift = random_number * self.orthogonalshift_max * 2 - self.orthogonalshift_max
            self.setpoints[number].orthogonalshift += shift * self.position_mutation_step
        else:
            raise NotImplementedError("Non-perpendicular shift mutation is not implemented.")
        self.setpoints[number].update_shifted_position()

    def mutation_timestamp_random_walk(self, number, random_number: float):
        if number == 0:
            raise ValueError("Cannot mutate the timestamp of the first setpoint (initial velocity).")
        else:
            step = random_number * self.setpoints[number].max_timestamp
            self.setpoints[number].timestamp += step*self.time_mutation_step

    def mutation_timestamp_fixed(self, number, random_number: float):
        if number == 0:
            raise ValueError("Cannot mutate the timestamp of the first setpoint (initial velocity).")
        else:
            self.setpoints[number].timestamp = (1.0 - (random_number * self.time_mutation_step)) * self.setpoints[number].max_timestamp


