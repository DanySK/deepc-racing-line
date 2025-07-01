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
        self.visualization_list = []
        self.track_name = racetrack
        self.output_folder = "results_" + self.track_name + "Gens"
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
        
        self.outer, self.inner = self._compute_track_boundaries(self.centerline, w_left, w_right)

        self.setpoints = []
        self.curvature_threshold = curvature_threshold_in
        self.minimal_straight_length = minimal_straight_length_in
        self.minimal_velocity = minimal_velocity_in
        self.initial_velocity = initial_velocity_in
        self.time_mutation_step = time_mutation_step_in
        self.position_mutation_step = position_mutation_step_in
        self.memory_efficient = memory_efficient_in

        self.frequency = 100.0
        self.laptime = 0.0
        self.orthogonalshift_max = 10.0
        self.is_setpoints_generated = False
        self.is_path_generated = False
        self.is_trajectory_generated = False
        self.is_error = False

    def _compute_track_boundaries(self, centerline, left_widths, right_widths):
        """
        Computes the inner and outer boundaries of a track given its centerline 
        and the widths to the left and right at each point.
        This function calculates the boundaries of a track by offsetting 
        the centerline points by the specified left and right widths along 
        the normal direction at each point.
        The normals are computed by rotating the tangent 
        vectors of the centerline 90 degrees counterclockwise.
        Args:
            centerline (array-like): An (N, 2) array of (x, y) coordinates representing the track's centerline.
            left_widths (array-like): A 1D array of length N specifying the distance from each centerline point to the outer (left) boundary.
            right_widths (array-like): A 1D array of length N specifying the distance from each centerline point to the inner (right) boundary.
        Returns:
            tuple: A tuple (inner_boundary, outer_boundary), where each is an (N, 2) array of (x, y) coordinates representing the inner (right) and outer (left) track boundaries, respectively.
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
    
    def _curvature_of_centerline(self, centerline):
        """
        Computes the curvature at each point along a given centerline.
        This function calculates the heading angles between consecutive points on the centerline,
        then computes the curvature as the change in heading angle divided by the segment length.
        The curvature at the start and end points is set to zero.
        Args:
            centerline (list of tuple or list): A sequence of (x, y) coordinates representing the centerline.
        Returns:
            list of float: A list of curvature values for each point along the centerline.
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
     
    def _is_trajectory_on_the_track(self):
        """
        Checks whether the trajectory generated by the simulation stays within the track boundaries.
        This function iterates through the simulation results and verifies that each point of the trajectory
        lies within the area defined by the outer and inner polygons of the track. If any point is found to be
        outside the valid track area (either outside both polygons or inside both polygons), the function returns False.
        If all points are valid, it returns True.
        Returns:
            bool: True if the entire trajectory stays within the track boundaries, False otherwise.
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
        Adds a tuple containing the trajectory status, simulation time, and simulation results to the visualization list.
        This function calculates the simulation time based on the length of the simulation results,
        then appends a tuple with the provided trajectory status, the computed simulation time, 
        and the simulation results to the visualization list for later visualization or analysis.
        Args:
            is_trajectory_on_the_track (bool): Indicates whether the trajectory remains on the track (True) or not (False).
        Returns:
            None: This function does not return a value. It updates the `visualization_list` attribute in place.
        """
        simulation_time = float(len(self.simulation_results))/100.0
        self.visualization_list.append((is_trajectory_on_the_track, simulation_time, self.simulation_results))

    def learning_visualization(self):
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

        if len(self.visualization_list) == 1:
            visual.add_landscape(self.trajectory, "--")

        for idx, each in enumerate(self.visualization_list):
            color = plt.cm.viridis(idx / len(self.visualization_list))
            color = matplotlib.colors.to_hex(color)
            visual.add_state_path(each[2], color, 5*idx, f"Try {idx}")

        visual.compression(10)
        visual.generate_gif(name="img/"+self.track_name+".gif")

    def _generate_path(self):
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

    def _resample_path_segment(self, segment: np.ndarray, duration: float, initial_velocity: float, last_point: np.ndarray) -> np.ndarray:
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

        acceleration = 2.0 * (total_length - initial_velocity * duration) / (duration ** 2)
        final_velocity = initial_velocity + acceleration * duration
        num_samples = int(duration * self.frequency)

        desired_lengths = []
        for i in range(num_samples):
            instant_length = initial_velocity * i / self.frequency + 0.5 * acceleration * (i / self.frequency) ** 2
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
        
        return np.array(resampled), final_velocity

    def _generate_trajectory(self):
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
        if self.is_path_generated == False:
            raise Exception("Path must be generated before generating the trajectory.")

        # Match setpoints to closest indices on the path
        matched_indices = []
        for each in self.setpoints:
            position = each.get_nd_position()
            distances = np.linalg.norm(self.path.T - position, axis=1)
            matched_index = np.argmin(distances)
            matched_indices.append(matched_index)

        result = []  # Start with the first setpoint position
        last_point = self.setpoints[0].get_nd_position()
        instant_velocity = self.initial_velocity

        for i in range(len(matched_indices) - 1):
            idx_start = int(matched_indices[i])
            idx_end = int(matched_indices[i + 1])

            segment = self.path.T[idx_start:idx_end+1]

            duration = self.setpoints[i+1].timestamp
            
            resampled_segment, instant_velocity = self._resample_path_segment(segment, duration, instant_velocity, last_point)
            last_point = resampled_segment[-1]  # Update last point for the next segment
            result.append(resampled_segment)

        # Add final setpoint to close path
        result.append(self.path.T[matched_indices[-1]][None, :])

        self.trajectory = np.vstack(result)
        self.is_trajectory_generated = True

    def trajectory_update(self):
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
        self._generate_path()
        self._generate_trajectory()
        self._save_trajectory(self.trajectory)
        self.laptime = float(len(self.trajectory))/self.frequency
        return self.laptime

    def _distance_of_centerline(self, index) -> float:
        """
        Calculates the cumulative distance along the centerline up to a specified index.
        This function computes the sum of Euclidean distances between consecutive points
        on the centerline from the start up to the given index.
        Args:
            index (int): The index up to which the distance along the centerline is calculated.
                Must be greater than or equal to 1 and less than the length of self.centerline.
        Returns:
            float: The total distance along the centerline from the start to the specified index.
        """
        
        distance = 0.0
        for i in range(1, index + 1):
            distance += np.linalg.norm(np.array(self.centerline[i]) - np.array(self.centerline[i - 1]))
        return distance

    def compute_constant_timestamp(self):
        """
        Computes and assigns constant timestamps to each 
        setpoint in the trajectory based on a minimal velocity.
        This method iterates through the generated setpoints and 
        calculates the time required to travel between consecutive setpoints,
        assuming a constant minimal velocity. It updates each setpoint 
        with a safe timestamp and assigns a unique identifier.
        Raises:
            ValueError: If setpoints have not been generated prior to calling this method.
        Arguments:
            None
        Returns:
            None
        """

        if self.is_setpoints_generated == False:
            raise ValueError("Setpoints have not been generated yet. Call generate_setpoints() first.")
        
        for idx, each in enumerate(self.setpoints):
            each.update_shifted_position()
            if not idx == 0:
                distance = self.setpoints[idx].get_distance_from_start() - self.setpoints[idx-1].get_distance_from_start()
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
        curvatures = self._curvature_of_centerline(crl)       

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

                    self.setpoints.append(usp.Universal_SetPoint(crl, self._distance_of_centerline(speed_index), "Speed")) # Speed point
                    self.setpoints.append(usp.Universal_SetPoint(crl, self._distance_of_centerline(brake_index), "Brake")) # Brake point
                brake_series.clear()

            else:
                if len(turn_series) > 2:
                    self.setpoints.append(usp.Universal_SetPoint(crl, self._distance_of_centerline(turn_series[0]), "Entry")) # Entry point
                if len(turn_series) > 1:
                    # Add mid point                      
                    mid_index = turn_series[len(turn_series) // 2]
                    self.setpoints.append(usp.Universal_SetPoint(crl, self._distance_of_centerline(mid_index), "Apex")) # Mid point
                if len(turn_series) > 2:
                    self.setpoints.append(usp.Universal_SetPoint(crl, self._distance_of_centerline(turn_series[-1]), "Exit")) # Exit point
                turn_series.clear()
                brake_series.append(idx)
        
        self.setpoints.append(usp.Universal_SetPoint(crl, self._distance_of_centerline(idx), "Brake")) # Finish point
        
        self.is_setpoints_generated = True
        self.compute_constant_timestamp()

    def _save_trajectory(self, trajectory):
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
        self.hash = base64.b64encode(hashlib.md5(
            str(trajectory).encode()).digest()).replace(b'=', b'a').replace(b'/', b'a').decode()
        
        os.makedirs(self.output_folder, exist_ok=True)
        beacon_file = os.path.join(self.output_folder, self.track_name+self.hash+".txt")

        if self.memory_efficient and os.path.exists(beacon_file):
            print("Beacon file founded, skipping trajectory saving.")
        else:
            output_file = os.path.join(self.output_folder, self.track_name+self.hash+".csv")
            with open(output_file, mode='w', newline='') as csv_file:
                csv_writer = csv.writer(csv_file, delimiter='\t')
                csv_writer.writerows(trajectory)
            print(f"Trajectory saved to {output_file}")

    def run_simulation(self, parameters_in: dict = {}):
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
        if self.is_trajectory_generated == False:
            raise Exception("Trajectory must be generated before running the simulation.")
        
        beacon_file = os.path.join(self.output_folder, self.track_name+self.hash+".txt")

        force_simulation = parameters_in.get("force_simulation", False)

        if self.memory_efficient and os.path.exists(beacon_file) and not force_simulation:
            with open(beacon_file, "r") as f:
                value = float(f.read().strip())
                return value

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
        self.simulation_results = obj.trajectory_tracking()
        if hasattr(obj, 'result_action'):
            self.simulation_actions = obj.result_action.copy()
        self.rss = obj.rss
        self.is_error = obj.state.is_error()
        car_is_on_track = self._is_trajectory_on_the_track()
        if self.is_error or not car_is_on_track:
            returned_value = -1e8
        else:
            returned_value = self.laptime

        if self.memory_efficient:
            output_file = os.path.join(self.output_folder, self.track_name+self.hash+".csv")
            os.remove(output_file)
            deepc_file = obj.get_file_name()
            os.remove(deepc_file+".json")
            os.remove(deepc_file+".npy")
            with open(beacon_file, "w") as f:
                f.write(str(returned_value))

        return returned_value
   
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


