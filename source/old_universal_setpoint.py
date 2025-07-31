import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev

class Universal_SetPoint:
    def __init__(self, centerline: list, disntance_from_start: float, description='None'):
        """
        Initializes a new instance of the class with the provided centerline, distance from start, and an optional description.
        Args:
            centerline (list): The centerline coordinates or points.
            disntance_from_start (float): The distance from the start point along the centerline.
            description (str, optional): A textual description for the instance. Defaults to 'None'.
        Attributes:
            centerline (list): A copy of the provided centerline.
            disntance_from_start (float): The distance from the start point.
            timestamp (float): The current timestamp, initialized to 0.0.
            max_timestamp (float): The maximum timestamp, initialized to 0.0.
            directionalshift (float): The directional shift value, initialized to 0.0.
            orthogonalshift (float): The orthogonal shift value, initialized to 0.0.
            description (str): The description of the instance.
            minimal_shift (float): The minimal shift value, initialized to 0.1.
            id (int): The identifier for the instance, initialized to 0.
        """
        self.centerline = centerline.copy()
        self.disntance_from_start = disntance_from_start

        self.timestamp = 0.0
        self.max_timestamp = 0.0

        self.directionalshift = 0.0
        self.orthogonalshift = 0.0

        self.description = description

        self.minimal_shift = 0.1
        self.id = 0

    def update_shifted_position(self):
        """
        Updates the shifted position and directional subpoint along a centerline with applied orthogonal and directional shifts.
        This method performs the following steps:
        1. Computes cumulative distances along the centerline.
        2. Interpolates the x and y coordinates along the centerline based on the current distance from the start plus a directional shift.
        3. Calculates a subpoint further along the centerline by a minimal shift.
        4. Determines the direction and perpendicular vectors at the current position.
        5. Updates `self.shifted_position` by applying an orthogonal shift to the interpolated point.
        6. Updates `self.directional_subpoint` by applying a minimal shift in the direction of the centerline from the shifted position.
        Attributes used:
            self.centerline (list of tuple): List of (x, y) coordinates representing the centerline.
            self.disntance_from_start (float): Current distance from the start of the centerline.
            self.directionalshift (float): Additional shift along the centerline direction.
            self.minimal_shift (float): Small shift used to compute the direction vector.
            self.orthogonalshift (float): Shift applied perpendicular to the centerline.
            self.shifted_position (np.ndarray): Updated position after applying the orthogonal shift.
            self.directional_subpoint (np.ndarray): Updated position after applying the minimal shift in the direction of the centerline.
        Requires:
            numpy as np
            scipy.interpolate.interp1d
        """

        if self.timestamp < 0.0:
            raise ValueError("Timestamp cannot be negative.")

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
        point = np.array([x_interp(self.disntance_from_start + self.directionalshift), 
                          y_interp(self.disntance_from_start + self.directionalshift)])
        
        subpoint = np.array([x_interp(self.disntance_from_start + self.directionalshift + self.minimal_shift), 
                             y_interp(self.disntance_from_start + self.directionalshift + self.minimal_shift)])
        
        dx = subpoint[0] - point[0]
        dy = subpoint[1] - point[1]

        perpendicular = np.array([dy, -dx]) # Perpendicular to the centerline
        perpendicular = perpendicular / np.linalg.norm(perpendicular)

        direction = np.array([dx, dy]) # Direction of the centerline
        direction = direction / np.linalg.norm(direction)
        
        self.shifted_position =  point + perpendicular * self.orthogonalshift
        self.directional_subpoint = self.shifted_position + direction * self.minimal_shift

    # API

    def get_position_x(self):
        return self.shifted_position[0]
    
    def get_position_y(self):
        return self.shifted_position[1]
    
    def get_directional_subpoint_x(self):
        return self.directional_subpoint[0]
    
    def get_directional_subpoint_y(self):
        return self.directional_subpoint[1]

    def get_nd_position(self):
        return np.array(self.shifted_position)
    
    def get_distance_from_start(self):
        return self.disntance_from_start + self.directionalshift
    
    def set_safe_timestamp(self, timestamp: float):
        self.timestamp = timestamp
        self.max_timestamp = timestamp

    def get_parameters(self):
        param_list = []
        param_list.append(self.disntance_from_start)
        param_list.append(self.directionalshift)
        param_list.append(self.orthogonalshift)
        param_list.append(self.timestamp)
        return param_list
