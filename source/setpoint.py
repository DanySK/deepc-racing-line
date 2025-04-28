import learning_engine
import learning_velocity
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt

class Abstract_SetPoint:
    """
    Abstract class for handling set points.
    """

    def __init__(self, point, next_position, description='None'):
        """
        Initialize the Abstract_SetPoint object with a track name.
        """
        self.point = point
        self.timestamp = 0.0
        self.max_timestamp = 0.0
        self.description = description
        dx = next_position[0] - point[0]
        dy = next_position[1] - point[1]
        self.perpendicular = np.array([dy, -dx]) # Perpendicular to the centerline
        self.perpendicular = self.perpendicular / np.linalg.norm(self.perpendicular)
        self.direction = np.array([dx, dy]) # Direction of the centerline
        self.direction = self.direction / np.linalg.norm(self.direction)

    def set_description(self, description):
        """
        Set the description of the set point.
        """
        self.description = description

    def set_safe_timestamp(self, timestamp):
        """
        Sets the safe timestamp for the object.
        This method updates the object's `timestamp` and `max_timestamp` attributes
        to the provided `timestamp` value.
        Args:
            timestamp (int or float): The timestamp value to set. It should represent
                                      a valid time in seconds or another appropriate unit.
        """        
        self.timestamp = timestamp
        self.max_timestamp = timestamp

    def set_shift(self, shift, timestamp):
        """
        Set the shift of the set point.
        """
        raise NotImplementedError("Subclasses must implement this method.")
    
    def get_position_x(self):
        """
        Get the position of the set point.
        """
        raise NotImplementedError("Subclasses must implement this method.")
    
    def get_position_y(self):
        """
        Get the position of the set point.
        """
        raise NotImplementedError("Subclasses must implement this method.")
    
    def get_nd_position(self):
        """
        Get the position of the set point.
        """
        return np.array([self.get_position_x(), self.get_position_y()])

class Straight_SetPoint(Abstract_SetPoint):
    def __init__(self, point, next_position, description='None'):
        """
        Initialize the Straight Set Point object.
        """
        super().__init__(point, next_position, description)
        self.directionalshift = 0.0

    def set_shift(self, shift, timestamp):
        """
        Set the directional shift of the set point.
        """
        self.directionalshift = shift
        self.timestamp = timestamp

    def get_position_x(self):
        """
        Get the position of the set point.
        """
        # TODO: Make a shifted position along the centerline for the central setpoint
        shifted_position =  self.point + self.direction * self.directionalshift
        return shifted_position[0]
    
    def get_position_y(self):
        """
        Get the position of the set point.
        """
        # TODO: Make a shifted position along the centerline for the central setpoint
        shifted_position =  self.point + self.direction * self.directionalshift
        return shifted_position[1]
    
    def get_directional_subpoint_x(self, minimal_shift=0.1):
        """
        Get the directional point of the set point.
        """
        return self.point[0] + self.direction[0] * minimal_shift
    
    def get_directional_subpoint_y(self, minimal_shift=0.1):
        """
        Get the directional point of the set point.
        """
        return self.point[1] + self.direction[1] * minimal_shift
        
class Corner_SetPoint(Straight_SetPoint):
    """
    Class to handle the set point for a given track.
    """

    def __init__(self, point, next_position, description='None'):
        """
        Initialize the Corner Set Point object.
        """
        super().__init__(point, next_position, description)
        self.orthogonalshift = 0.0
    
    def set_shift(self, shift, timestamp):
        """
        Set the orthogonal shift of the set point.
        """
        self.orthogonalshift = shift
        self.timestamp = timestamp

    def get_position_x(self):
        """
        Get the position of the set point.
        """
        shifted_position =  self.point + self.perpendicular * self.orthogonalshift
        return shifted_position[0]
    
    def get_position_y(self):
        """
        Get the position of the set point.
        """
        shifted_position =  self.point + self.perpendicular * self.orthogonalshift
        return shifted_position[1]

