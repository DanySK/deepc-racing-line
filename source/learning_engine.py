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
sys.path.append("DeePC/source")
sys.path.append("source")
import DeePC.source.deepc_tracking as deepc_tracking
import DeePC.source.graph as graph
import DeePC.source.model as model

class Abstract_Learning:
    def compute_track_boundaries(self, centerline, left_widths, right_widths):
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

    def save_trajectory(self, trajectory):
        self.hash = base64.b64encode(hashlib.md5(
            str(trajectory).encode()).digest()).replace(b'=', b'a').replace(b'/', b'a').decode()
        
        os.makedirs(self.output_folder, exist_ok=True)
        output_file = os.path.join(self.output_folder, self.track_name+self.hash+".csv")

        with open(output_file, mode='w', newline='') as csv_file:
            csv_writer = csv.writer(csv_file, delimiter='\t')
            csv_writer.writerows(trajectory)

        print(f"Trajectory saved to {output_file}")

    def trajectory_update(self, velocity=15.0):
        trajectory = self.resample_path(self.centerline, velocity)
        self.save_trajectory(trajectory)
        return float(len(trajectory))/100.0

    def run_simulation(self, track_upper_bound=100.0):
        """
        Run the simulation with the given trajectory.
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
            "max_tracking_error": 10.0,
            "pacejka_D": 1.6,
            "track": self.track_name+self.hash+".csv",
            "track_upper_bound": track_upper_bound,
        }
        obj = deepc_tracking.DEEPC_Tracking(parameters)
        self.simulation_results = obj.trajectory_tracking()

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
    
    def is_trajectory_on_the_track(self):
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
        simulation_time = float(len(self.simulation_results))/100.0
        self.visualization_list.append((is_trajectory_on_the_track, simulation_time, self.simulation_results))

    def learning_visualization(self):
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
