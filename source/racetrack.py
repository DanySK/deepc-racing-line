#!/usr/bin/env python

import os
import sys
import csv
import numpy as np
from shapely.geometry import Point, Polygon

sys.path.append("source")
from source.control_algorithm import RunResult
from source.setpoint import SetPoint

class Track:
    def __init__(self, track_name_in):
        """
        Initializes the track object by loading track data from a CSV file, computing track boundaries, and setting track properties.
        Args:
            track_name_in (str): The name of the track to load. Used to locate the corresponding CSV file in the racetrack-database.
        Raises:
            FileNotFoundError: If the specified track CSV file does not exist.
        Returns:
            None
        Notes:
            - The CSV file is expected to be located at 'racetrack-database/tracks/{track_name}.csv'.
            - The CSV file must have a header row, which is skipped during reading.
            - The centerline, left, and right boundary widths are extracted from the CSV.
            - Track boundaries are computed using the `_compute_track_boundaries` method.
            - The total track length and maximum lateral distance are calculated and stored as attributes.
        """

        self.track_name = track_name_in
        self.output_folder = "results_" + self.track_name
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
        
        self.boundary_outer, self.boundary_inner = self._compute_track_boundaries(self.centerline, w_left, w_right)

        self.track_length = np.sum(np.linalg.norm(np.diff(self.centerline, axis=0), axis=1))
        self.max_lateral_distance = max(max(w_left), max(w_right))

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
    
    def check_track_boundaries(self, result: RunResult) -> bool:
        """
        Checks whether all points in the given trajectory are within the track boundaries.
        This method verifies that each point in the provided trajectory lies between the inner and outer track boundaries.
        A point is considered valid if it is inside the outer boundary and outside the inner boundary.
        Args:
            result (RunResult): An object containing the actual trajectory as a sequence of points (with x and y attributes).
        Returns:
            bool: True if all points are within the track boundaries, False otherwise.
        Notes:
            - The method assumes that `self.boundary_outer` and `self.boundary_inner` are sequences of coordinates
              that define the outer and inner boundaries of the track, respectively.
            - The method uses the `Polygon` and `Point` classes from the `shapely.geometry` module.
            - If any point is either outside both boundaries or inside both boundaries, the function returns False.
        """        
        if not result.success:
            return False
        outer_poly = Polygon(self.boundary_outer)
        inner_poly = Polygon(self.boundary_inner)
        for each in result.actual_trajectory:
            point = Point(each.x, each.y)
            outer_res = outer_poly.contains(point)
            inner_res = inner_poly.contains(point)
            if (inner_res and outer_res) or ((not inner_res) and (not outer_res)):
                return False
        return True
    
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

    def to_initial_setpoints(
            self, 
            minimal_velocity: float,
            curvature_threshold: float,
            minimal_straight_length: float,
            number_of_setpoints_per_turn: int,
            max_orthogonal_shift: float,
            always_central: bool = False
        ) -> list[SetPoint]:
        ctr = self.centerline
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
                # If we are in a turn
                turn_series.append(idx)
                straight_length_m = distances[straight_series[-1]] - distances[straight_series[0]] if straight_series else 0
                if straight_length_m > minimal_straight_length:
                    # If we have a straight segment
                    for j in range(number_of_setpoints_per_turn):
                        position = distances[straight_series[0]] + j * (straight_length_m / (number_of_setpoints_per_turn - 1))
                        setpoint = SetPoint(position, 0.0, minimal_velocity)
                        setpoints.append(setpoint)
                straight_series.clear()
            else:
                # If we are in a straight segment
                if len(turn_series) > 1:
                    # If we have a turn segment
                    turn_length_m = distances[turn_series[-1]] - distances[turn_series[0]]
                    for j in range(number_of_setpoints_per_turn):
                        position = distances[turn_series[0]] + j * (turn_length_m / (number_of_setpoints_per_turn - 1))
                        # Compute longitude (orthogonal shift) linearly from -max_orthogonal_shift to max_orthogonal_shift
                        turn_direction = 1 if curvature[turn_series[0]] > 0 else -1
                        longitude = turn_direction * max_orthogonal_shift - 2 * turn_direction * max_orthogonal_shift * j / (number_of_setpoints_per_turn - 1)
                        setpoint = SetPoint(position, 0.0 if always_central else longitude, minimal_velocity)
                        setpoints.append(setpoint)
                turn_series.clear()
                straight_series.append(idx)
        
        finish_point = SetPoint(distances[-1], 0.0, minimal_velocity)
        setpoints.append(finish_point)
        return setpoints

    