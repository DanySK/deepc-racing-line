#!/usr/bin/env python

from __future__ import annotations
import numpy as np
from scipy.interpolate import interp1d


class SetPoint:
    def __init__(self, distance_from_start_in, lateral_distance_in, velocity_in):
        """
        Initializes a new instance of the class with specified distance from start, lateral distance, and velocity.
        Args:
            - distance_from_start_in (float): The distance from the starting point.
            - lateral_distance_in (float): The lateral (sideways) distance.
            - velocity_in (float): The velocity value.
        Returns:
            None
        Notes:
            This constructor assigns the provided values to the corresponding instance attributes.
        """

        self.distance_from_start = distance_from_start_in
        self.lateral_distance = lateral_distance_in
        self.velocity = velocity_in

    def get_position(self, centerline: np.ndarray):
        """
        Calculates a shifted position and a directional subpoint along a given centerline based on the object's distance from the start and lateral offset.
        Args:
            centerline (np.ndarray): An array of shape (N, 2) representing the sequence of (x, y) coordinates that define the centerline path.
        Returns:
            - shifted_position (np.ndarray): The (x, y) coordinates of the position shifted laterally from the centerline at the specified distance.
            - directional_subpoint (np.ndarray): The (x, y) coordinates of a point slightly ahead in the direction of the centerline from the shifted position.
        Notes:
            - Requires the instance to have `self.distance_from_start` (float) and `self.lateral_distance` (float) attributes.
            - Uses linear interpolation to compute positions along the centerline.
            - The perpendicular direction is computed to shift the position laterally.
            - The function assumes the centerline is sufficiently sampled and not degenerate.
        """
        
        minimal_shift = 0.1  # Minimal shift to avoid division by zero

        distances = [0]
        for i in range(1, len(centerline)):
            dx = centerline[i][0] - centerline[i - 1][0]
            dy = centerline[i][1] - centerline[i - 1][1]
            distances.append(distances[-1] + np.sqrt(dx**2 + dy**2))
        # Interpolate x and y coordinates based on the given distance
        x_coords = [point[0] for point in centerline]
        y_coords = [point[1] for point in centerline]
        x_interp = interp1d(distances, x_coords, kind='linear', fill_value="extrapolate")
        y_interp = interp1d(distances, y_coords, kind='linear', fill_value="extrapolate")

        # Find the x and y coordinates at the given distance
        point = np.array([x_interp(self.distance_from_start), 
                          y_interp(self.distance_from_start)])
        
        subpoint = np.array([x_interp(self.distance_from_start + minimal_shift), 
                             y_interp(self.distance_from_start + minimal_shift)])
        
        dx = subpoint[0] - point[0]
        dy = subpoint[1] - point[1]

        perpendicular = np.array([dy, -dx]) # Perpendicular to the centerline
        perpendicular = perpendicular / np.linalg.norm(perpendicular)

        direction = np.array([dx, dy]) # Direction of the centerline
        direction = direction / np.linalg.norm(direction)
        
        shifted_position =  point + perpendicular * self.lateral_distance
        directional_subpoint = shifted_position + direction * minimal_shift

        return shifted_position, directional_subpoint
    
    def collapse(self, other: SetPoint) -> SetPoint:
        
        new_distance = (self.distance_from_start + other.distance_from_start) / 2
        new_lateral = (self.lateral_distance + other.lateral_distance) / 2
        new_velocity = (self.velocity + other.velocity) / 2

        return SetPoint(new_distance, new_lateral, new_velocity)
    
    def as_array(self) -> np.ndarray:
        """
        Returns a numpy array representation of the SetPoint object.
        Returns:
            np.ndarray: Array of [distance_from_start, lateral_distance, velocity].
        """
        return np.array([self.distance_from_start, self.lateral_distance, self.velocity])
