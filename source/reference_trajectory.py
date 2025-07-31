#!/usr/bin/env python

import sys
import os
import base64
import hashlib
import csv
import numpy as np
from scipy.interpolate import splprep, splev
sys.path.append("source")
from source.track import Track
from source.setpoint import SetPoint
import matplotlib.pyplot as plt
from optimization import Optimization

class ReferenceTrajectory:
    def __init__(self, track_in: Track, setpoints_in: list[SetPoint]):
        """
        Initializes the object with a given track.
        Args:
            track_in (Track): The track object to be used for initialization.
        Returns:
            None
        Notes:
            The provided track_in is stored as an instance variable for later use.
        """        
        self.track = track_in
        self.setpoints = self._collapse(sorted(setpoints_in, key=lambda sp: sp.distance_from_start))
        self.optimization = Optimization.singleton
        
    def _resample_path_velocity_segment(self, segment: np.ndarray, velocity: float, previous_velocity: float, last_point: np.ndarray, frequency: float) -> np.ndarray:
        """
        Resample a given path segment to match a specified duration and initial velocity.
        This function adjusts the sampling of a path segment such that the resulting
        path adheres to a desired duration and initial velocity, while maintaining
        smooth transitions between points.
        Args:
            segment (np.ndarray): A 2D array of shape (N, D) representing the path segment,
                      where N is the number of points and D is the dimensionality
                      of each point.
            velocity (float): The desired final velocity at the end of the path segment.
            previous_velocity (float): The initial velocity at the start of the path segment.
            last_point (np.ndarray): The last point from the previous segment for continuity.
            frequency (float): The sampling frequency (Hz) to determine the number of samples.
        Returns:
            np.ndarray: A 2D array of shape (M, D) representing the resampled path segment,
                where M is the number of resampled points.
        Notes:
            - The function computes the cumulative arc length of the input segment and uses
              kinematic equations to determine the desired arc lengths at each resampled point.
            - Linear interpolation is performed between points in the original segment to
              compute the resampled points.
            - The `frequency` argument is used to determine the number of samples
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
        num_samples = int(duration * frequency)

        desired_lengths = []
        for i in range(num_samples):
            instant_length = previous_velocity * i / frequency + 0.5 * acceleration * (i / frequency) ** 2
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

    def to_reference_points(self, frequency: float = 100.0) -> np.ndarray:
        """
        Generates a smooth reference trajectory based on a list of setpoints for a given track.
        The method sorts the provided setpoints by their distance from the start, interpolates a smooth path
        using spline fitting, and then generates reference points along this path. Each segment between setpoints
        is resampled according to the specified velocities and the provided frequency, resulting in a continuous
        trajectory suitable for trajectory tracking or planning tasks.
        Args:
            setpoints (list[SetPoint]): 
            A list of SetPoint objects, each containing position and velocity information, 
            and a method to retrieve their position relative to the track centerline.
            frequency (float, optional): 
            The sampling frequency (Hz) used to determine the number of samples for resampling each segment.
            Defaults to 100.0.
        Returns:
            np.ndarray: 
            An array of shape (N, 2) representing the generated reference trajectory points (x, y) 
            along the path, resampled according to the setpoint velocities and frequency.
        Notes:
            - The method assumes that each SetPoint object has a `get_position(centerline)` method and a `velocity` attribute.
            - The trajectory is generated using cubic spline interpolation for smoothness.
            - The number of points for the path is fixed at 5000.
            - The method relies on an internal `_resample_path_velocity_segment` function for segment resampling.
            - The final trajectory includes all segments between setpoints and the last setpoint position.
            - The `frequency` argument controls the temporal resolution of the generated trajectory.
        """
        
        ######
        # Step 1: Generate path
        ######
        number_of_points_for_path = 50000

        spline_setpoint_x = []
        spline_setpoint_y = []

        for each in self.setpoints:
            point, subpoint = each.get_position(self.track.centerline)

            spline_setpoint_x.append(point[0])
            spline_setpoint_y.append(point[1])
            spline_setpoint_x.append(subpoint[0])
            spline_setpoint_y.append(subpoint[1])

        tck, u = splprep([spline_setpoint_x, spline_setpoint_y], s=0)
        u_fine = np.linspace(0, 1, number_of_points_for_path)
        x_smooth, y_smooth = splev(u_fine, tck)
        path = np.array([x_smooth, y_smooth])

        ######
        # Step 2: Generate reference points
        ######

        # Match setpoints to closest indices on the path
        matched_indices = []
        for each in self.setpoints:
            point, subpoint = each.get_position(self.track.centerline)
            distances = np.linalg.norm(path.T - point, axis=1)
            matched_index = np.argmin(distances)
            matched_indices.append(matched_index)

        result = []  # Start with the first setpoint position
        last_point = self.setpoints[0].get_position(self.track.centerline)
        previous_velocity = self.setpoints[0].velocity

        for i in range(len(matched_indices) - 1):
            idx_start = int(matched_indices[i])
            idx_end = int(matched_indices[i + 1])

            segment = path.T[idx_start:idx_end+1]

            velocity = self.setpoints[i+1].velocity

            resampled_segment = self._resample_path_velocity_segment(segment, velocity, previous_velocity, last_point, frequency)
            previous_velocity = velocity  # Update previous velocity for the next segment
            last_point = resampled_segment[-1]  # Update last point for the next segment
            result.append(resampled_segment)

            # Add final setpoint to close path
            #result.append(path.T[matched_indices[-1]][None, :])

            trajectory = np.vstack(result)

        return trajectory

    def save_reference_points(self, trajectory: np.ndarray, track_name: str, output_folder: str) -> None:
        hash = base64.b64encode(hashlib.md5(
            str(trajectory).encode()).digest()).replace(b'=', b'a').replace(b'/', b'a').decode()

        os.makedirs(output_folder, exist_ok=True)
        output_file = os.path.join(output_folder, track_name+hash+".csv")
        with open(output_file, mode='w', newline='') as csv_file:
            csv_writer = csv.writer(csv_file, delimiter='\t')
            csv_writer.writerows(trajectory)
        return track_name+hash+".csv"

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

    def get_initial_setpoints(
            self, 
            minimal_velocity: float,
            curvature_threshold: float,
            minimal_straight_length: float,
            number_of_setpoints_per_turn: int,
            max_orthogonal_shift: float
        ) -> list[SetPoint]:
        ctr = self.track.centerline
        curvature = self._curvature_of_centerline(ctr)
        distances = np.cumsum(np.linalg.norm(np.diff(ctr, axis=0), axis=1))

        setpoints = []

        turn_series = []
        straight_series = []

        for idx in range(len(curvature)):

            if idx == 0:
                # First point
                first = SetPoint(0.0, 0.0, minimal_velocity)  # Start point
                setpoints.append(first)
                continue

            if (curvature[idx] > curvature_threshold or curvature[idx] < -curvature_threshold) and curvature[idx - 1] * curvature[idx] > 0:
                turn_series.append(idx)
                straight_length_m = distances[straight_series[-1]] - distances[straight_series[0]] if straight_series else 0
                if straight_length_m > minimal_straight_length:
                    for j in range(number_of_setpoints_per_turn):
                        position = distances[straight_series[0]] + j * (straight_length_m / (number_of_setpoints_per_turn - 1))
                        setpoint = SetPoint(position, 0.0, minimal_velocity)
                        setpoints.append(setpoint)
                straight_series.clear()
            else:
                if len(turn_series) > 1:
                    turn_length_m = distances[turn_series[-1]] - distances[turn_series[0]]
                    for j in range(number_of_setpoints_per_turn):
                        position = distances[turn_series[0]] + j * (turn_length_m / (number_of_setpoints_per_turn - 1))
                        setpoint = SetPoint(position, 0.0, minimal_velocity)
                        setpoints.append(setpoint)
                turn_series.clear()
                straight_series.append(idx)
        
        finish_point = SetPoint(distances[-1], 0.0, minimal_velocity)
        setpoints.append(finish_point)
        return setpoints

    def plot_reference_trajectory(self, trajectory: np.ndarray):
        """
        Plots the reference trajectory on a given axis.
        Args:
            trajectory (np.ndarray): 
                A 2D array of shape (N, 2) representing the reference trajectory points (x, y).
            ax (matplotlib.axes.Axes, optional): 
                The axis on which to plot the trajectory. If None, a new figure and axis will be created.
        Returns:
            matplotlib.axes.Axes: 
                The axis with the plotted reference trajectory.
        """
        
        
        fig, ax = plt.subplots()
        
        ax.plot(trajectory[:, 0], trajectory[:, 1], label='Reference Trajectory')
        ax.plot(self.track.boundary_outer[:, 0], self.track.boundary_outer[:, 1], 'r--', label='Outer Boundary')
        ax.plot(self.track.boundary_inner[:, 0], self.track.boundary_inner[:, 1], 'g--', label='Inner Boundary')
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')
        ax.set_title('Reference Trajectory Plot')
        ax.legend()
        plt.show()

    def _collapse(self, setpoints: list[SetPoint]):
        setpoints_in = setpoints.copy()
        setpoints_out = []
        changed = True
        while changed:
            changed = False
            for i in range(len(setpoints_in)):
                if i == 0:
                    setpoints_out.append(setpoints_in[0])
                    continue
                # Check the distance to collapse
                if setpoints_in[i].distance_from_start - setpoints_in[i-1].distance_from_start < self.optimization.distance_to_collapse:
                    if i > 1:
                        new_setpoint = setpoints_in[i-1].collapse(setpoints_in[i])
                        setpoints_out.append(new_setpoint)
                        changed = True
                else:
                    setpoints_out.append(setpoints_in[i])
            setpoints_in = setpoints_out.copy()
            setpoints_out.clear()
        return setpoints_in
