#!/usr/bin/env python

import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from shapely.geometry import Point, Polygon
import base64
import hashlib

import sys
import os
from deprecated import deprecated
sys.path.append("DeePC/source")
sys.path.append("source")
import DeePC.source.deepc_tracking as deepc_tracking
import DeePC.source.graph as graph
import DeePC.source.model as model



class Abstract_Learning:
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
    
    def __init__(self, racetrack: str):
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
        self.output_folder = "results_"+self.track_name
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

    def save_trajectory(self, trajectory):
        """
        Saves a given trajectory to a CSV file with a unique hash-based filename.
        Args:
            trajectory (list of lists): The trajectory data to be saved, where each inner list 
                                        represents a row in the CSV file.
        Behavior:
            - Generates a unique hash for the trajectory using MD5 and encodes it in base64.
            - Replaces certain characters in the hash to ensure compatibility with file naming.
            - Creates the output folder if it does not already exist.
            - Saves the trajectory data to a CSV file in the specified output folder, using a 
              tab delimiter.
            - Prints the file path of the saved trajectory.
        """

        self.hash = base64.b64encode(hashlib.md5(
            str(trajectory).encode()).digest()).replace(b'=', b'a').replace(b'/', b'a').decode()
        
        os.makedirs(self.output_folder, exist_ok=True)
        output_file = os.path.join(self.output_folder, self.track_name+self.hash+".csv")

        with open(output_file, mode='w', newline='') as csv_file:
            csv_writer = csv.writer(csv_file, delimiter='\t')
            csv_writer.writerows(trajectory)

        print(f"Trajectory saved to {output_file}")

    def run_simulation(self, track_upper_bound=100.0, max_tracking_error=10.0):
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
        N = 50
        parameters = {
            "Q": [1, 1, 1, 100],
            "R": [0.0, 0.0],
            "prediction_horizon": 8,
            "algorithm": "deepc",
            "save_folder": self.output_folder,
            "lambda_g": 10.0 * float(N) / 100.0,
            "lambda_y": [2e2] * 4,
            "N": N,
            "max_tracking_error": max_tracking_error,
            "pacejka_D": 1.6,
            "track": self.track_name+self.hash+".csv",
            "track_upper_bound": track_upper_bound,
        }
        obj = deepc_tracking.DEEPC_Tracking(parameters)
        self.simulation_results = obj.trajectory_tracking()
        self.rss = obj.rss
        self.is_error = obj.state.is_error()
    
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
            if not outer_res:
                self.simulation_results = list_before_falure
                return False
            inner_res = inner_poly.contains(point)
            if inner_res:
                self.simulation_results = list_before_falure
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

##########################
### Deprecated methods ###
##########################

    @deprecated
    def resample_path(self, centerline, velocity, dt=0.01):
        """
        Resample a path of 2D points to move with a constant velocity and fixed update rate.

        Args:
            points (list of tuple): List of (x, y) points.
            velocity (float): Desired constant velocity (units/second).
            dt (float): Time step between updates (seconds), default 0.01 for 100Hz.

        Returns:
            list of tuple: Resampled (x, y) points.
        """
        points = np.array(centerline)
        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cum_distances = np.insert(np.cumsum(distances), 0, 0)
        total_distance = cum_distances[-1]

        step_distance = velocity * dt
        num_steps = int(np.floor(total_distance / step_distance))
        new_distances = np.linspace(0, total_distance, num_steps)

        resampled_points = []
        for d in new_distances:
            i = np.searchsorted(cum_distances, d) - 1
            i = np.clip(i, 0, len(points) - 2)
            t = (d - cum_distances[i]) / distances[i] if distances[i] > 0 else 0
            interp_point = (1 - t) * points[i] + t * points[i + 1]
            resampled_points.append(tuple(interp_point))

        return resampled_points
    
    @deprecated
    def is_point_on_track_from_boundaries(self, points: list):
        outer_poly = Polygon(self.outer)
        inner_poly = Polygon(self.inner)    
        for each in points:
            outer_res = outer_poly.contains(Point(each))
            if not outer_res:
                return False
            inner_res = inner_poly.contains(Point(each))
            if inner_res:
                return False
        return True
    
    @deprecated
    def visualize_results(self):
        visual_params = {
            "name": self.track_name,
            "xwin": 225,
            "ywin": 100,
            "vehicle_length": 5,
            "vehicle_width": 2,
        }
        os.makedirs("img", exist_ok=True)
        visual = graph.graph_follow(visual_params)
        visual.add_state_path(self.simulation_results, "blue", 0, "Racecar")
        visual.add_landscape(self.outer, "--")
        visual.add_landscape(self.inner, "--")
        visual.compression(10)
        visual.generate_gif(name="img/"+self.track_name+".gif")

    @deprecated
    def trajectory_update(self, velocity=15.0):
        trajectory = self.resample_path(self.centerline, velocity)
        self.save_trajectory(trajectory)
        return float(len(trajectory))/100.0
