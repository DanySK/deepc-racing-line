import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev

class Universal_SetPoint:
    """
    Universal class for handling all kind of set points.
    """

    def __init__(self, centerline: list, disntance_from_start: float, description='None'):
        """
        Initialize the Abstract_SetPoint object with a track name.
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

    def recombination(self, other):
        """
        Recombination of two set points.
        """
        
        # Check if id and distance_from_start are the same
        if self.id != other.id:
            raise ValueError("Set points must have the same id for recombination.")
        
        # Check timestamp
        common_timestamp = (self.timestamp + other.timestamp) / 2.0
        self.timestamp = common_timestamp

        # Check directionalshift
        if self.directionalshift == 0.0:
            self.directionalshift = other.directionalshift
        elif other.directionalshift != 0.0:
            self.directionalshift = (self.directionalshift + other.directionalshift) / 2.0

        # Check orthogonalshift
        if self.orthogonalshift == 0.0:
            self.orthogonalshift = other.orthogonalshift
        elif other.orthogonalshift != 0.0:
            self.orthogonalshift = (self.orthogonalshift + other.orthogonalshift) / 2.0

    def get_parameters(self):
        param_list = []
        param_list.append(self.disntance_from_start)
        param_list.append(self.directionalshift)
        param_list.append(self.orthogonalshift)
        param_list.append(self.timestamp)
        return param_list

    def update_shifted_position(self):

        # Find the cumulative distances along the centerline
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
        """
        Set the timestamp to a safe value.
        """
        self.timestamp = timestamp
        self.max_timestamp = timestamp
