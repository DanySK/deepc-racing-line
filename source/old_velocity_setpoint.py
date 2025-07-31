import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev

"""
Instruction:
-------------
This class represents a velocity set-point along a given centerline path. 
To ensure data consistency and correctness, you should interact with the class as follows:
1. **Set Parameters:**  
    Make all changes to the set-point's state 
    (such as distance, shifts, or velocity) 
    only through the provided "set" methods. 
    Do not modify attributes directly.
2. **Update State:**  
    After making any changes using the "set" methods, 
    you must call the `update()` method. 
    This updates the internal position and 
    prepares all necessary data for retrieval.
3. **Get Results:**  
    Retrieve results and information only 
    through the provided "get" methods. 
    Do not access attributes directly.
**Summary:**  
Always use "set" methods to modify, 
call `update()` to process, 
and use "get" methods to retrieve results.

"""

class Velocity_SetPoint:

    NONE = "None"
    SPEED = "Speed"
    BRAKE = "Brake"
    ENTRY = "Entry"
    APEX = "Apex"
    EXIT = "Exit"

    def __init__(self, centerline: list, distance_from_start: float, description=NONE, max_orthogonal_shift=10.0, max_velocity=100.0):
        """
        Initializes a new instance of the set-point. 
        This class represents a point along a centerline 
        with a specified distance from the start,
        and allows for the calculation of a shifted 
        position based on velocity, directional shift, 
        and orthogonal shift.
        Args:
            centerline (list): The centerline coordinates or points for the path.
            disntance_from_start (float): The distance from the starting point along the centerline.
            description (str, optional): An optional description for the instance. Defaults to 'None'.
        Attributes:
            centerline (list): A copy of the provided centerline.
            disntance_from_start (float): The distance from the start along the centerline.
            description (str): Description of the instance.
            velocity (float): The velocity value, initialized to 0.0.
            directionalshift (float): The directional shift, initialized to 0.0.
            orthogonalshift (float): The orthogonal shift, initialized to 0.0.
            minimal_shift (float): The minimal shift constant, set to 0.1.
        """

        # Initializes a new instance of the class with the provided centerline, 
        # distance from start, and an optional description.
        self.centerline = centerline.copy()
        self.length_of_centerline = sum(np.linalg.norm(np.array(self.centerline[i]) - np.array(self.centerline[i - 1])) for i in range(1, len(self.centerline)))
        self.set_distance_from_start(distance_from_start)
        allowed_descriptions = [self.SPEED, self.BRAKE, self.ENTRY, self.APEX, self.EXIT, self.NONE]
        if description not in allowed_descriptions:
            raise ValueError(f"Description must be one of {allowed_descriptions}.")
        self.description = description
        self.max_orthogonal_shift = max_orthogonal_shift
        self.max_velocity = max_velocity
        # Local variables
        self.velocity = 0.0
        self.velocityshift = 0.0
        self.directionalshift = 0.0
        self.orthogonalshift = 0.0
        self.is_position_updated = False
        # Constant
        self.minimal_shift = 0.1

    def update(self):
        """
        Updates the shifted position along the centerline based on the current velocity, distance from start,
        and specified directional and orthogonal shifts.
        This method performs the following steps:
        1. Validates that the velocity is positive.
        2. Computes cumulative distances along the centerline.
        3. Interpolates the x and y coordinates along the centerline for a given distance.
        4. Calculates the main point and a subpoint at a minimal shift ahead.
        5. Determines the perpendicular and direction vectors at the current position.
        6. Updates `self.shifted_position` by applying the orthogonal shift.
        7. Updates `self.directional_subpoint` by applying the minimal shift in the direction of the centerline.
        Raises:
            ValueError: If the velocity is not a positive value.
        Attributes Updated:
            self.shifted_position (np.ndarray): The new shifted position after applying the orthogonal shift.
            self.directional_subpoint (np.ndarray): The subpoint shifted along the direction of the centerline.
        Assumes the following instance attributes are defined:
            self.velocity (float): The current velocity.
            self.centerline (list of tuple): List of (x, y) points defining the centerline.
            self.disntance_from_start (float): Distance from the start along the centerline.
            self.directionalshift (float): Additional shift along the centerline direction.
            self.minimal_shift (float): Small shift used to compute direction.
            self.orthogonalshift (float): Shift perpendicular to the centerline.
        """
        if self.is_position_updated:
            return
        
        if self.velocity + self.velocityshift <= 0.0:
            raise ValueError("Velocity must be a positive value.")

        distances = [0]
        for i in range(1, len(self.centerline)):
            dx = self.centerline[i][0] - self.centerline[i - 1][0]
            dy = self.centerline[i][1] - self.centerline[i - 1][1]
            distances.append(distances[-1] + np.sqrt(dx**2 + dy**2))

        # Interpolate x and y coordinates based on the given distance
        x_coords = [point[0] for point in self.centerline]
        y_coords = [point[1] for point in self.centerline]
        x_interp = interp1d(distances, x_coords, kind='linear', fill_value="extrapolate")
        y_interp = interp1d(distances, y_coords, kind='linear', fill_value="extrapolate")

        # Find the x and y coordinates at the given distance
        point = np.array([x_interp(self.distance_from_start + self.directionalshift), 
                          y_interp(self.distance_from_start + self.directionalshift)])
        
        subpoint = np.array([x_interp(self.distance_from_start + self.directionalshift + self.minimal_shift), 
                             y_interp(self.distance_from_start + self.directionalshift + self.minimal_shift)])
        
        dx = subpoint[0] - point[0]
        dy = subpoint[1] - point[1]

        perpendicular = np.array([dy, -dx]) # Perpendicular to the centerline
        perpendicular = perpendicular / np.linalg.norm(perpendicular)

        direction = np.array([dx, dy]) # Direction of the centerline
        direction = direction / np.linalg.norm(direction)
        
        self.shifted_position =  point + perpendicular * self.orthogonalshift
        self.directional_subpoint = self.shifted_position + direction * self.minimal_shift

        self.is_position_updated = True

    ####################
    #### API - Get #####
    ####################
    def get_position(self):
        if self.is_position_updated:
            return np.array(self.shifted_position)
        else:
            raise ValueError("After change, set-point has not been updated. Call update() first.")
        
    def get_subpoint(self):
        if self.is_position_updated:
            return np.array(self.directional_subpoint)
        else:
            raise ValueError("After change, set-point has not been updated. Call update() first.")

    def get_distance_from_start(self):
        if self.is_position_updated:
            return self.distance_from_start + self.directionalshift
        else:
            raise ValueError("After change, set-point has not been updated. Call update() first.")
        
    def get_velocity(self):
        if self.is_position_updated:
            return self.velocity + self.velocityshift
        else:
            raise ValueError("After change, set-point has not been updated. Call update() first.")
        
    ####################
    #### API - Set #####
    ####################

    def set_basic_velocity(self, velocity: float):
        """
        Sets the velocity for the set-point.
        Args:
            velocity (float): The new velocity value.
        """
        if velocity <= 0.0:
            raise ValueError("Velocity must be a positive value.")
        if velocity > self.max_velocity:
            raise ValueError("Velocity is too high. Maximum allowed is 100.0.")
        self.velocity = velocity
        self.is_position_updated = False

    def set_velocity_shift(self, velocity_shift: float):
        """
        Sets the velocity shift for the set-point.
        Args:
            velocity_shift (float): The new velocity shift value.
        """
        if self.velocity + velocity_shift <= 0.0:
            raise ValueError("Velocity shift cannot result in a non-positive velocity.")
        if self.velocity + velocity_shift > self.max_velocity:
            raise ValueError(f"Velocity shift is too high. Maximum allowed is {self.max_velocity}.")
        self.velocityshift = velocity_shift
        self.is_position_updated = False

    def set_shift(self, shift: float, direct: bool = False):
        """
        Sets the directional shift for the set-point.
        Args:
            directionalshift (float): The new directional shift value.
        """
        if direct:
            if self.distance_from_start + shift < 0.0:
                raise ValueError("Directional shift cannot result in a negative distance from start.")
            if self.distance_from_start + shift > self.length_of_centerline:
                raise ValueError(f"Directional shift cannot exceed the length of the centerline.")
            self.directionalshift = shift
        else:
            if abs(shift) > self.max_orthogonal_shift:
                raise ValueError(f"Shift is too high. Maximum allowed is lower.")
            self.orthogonalshift = shift
        self.is_position_updated = False

    def set_distance_from_start(self, distance: float):
        """
        Sets the distance from the start for the set-point.
        Args:
            distance (float): The new distance from the start.
        """
        if distance < 0.0:
            raise ValueError("Distance from start cannot be negative.")
        if distance > self.length_of_centerline:
            raise ValueError(f"Distance from start cannot exceed the length of the centerline.")
        self.distance_from_start = distance
        self.is_position_updated = False
