import learning_engine
import learning_velocity
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt

class SetPoint:
    """
    Class to handle the set point for a given track.
    """

    def __init__(self, point, direction, type_desc='None'):
        """
        Initialize the SetPoint object with a track name.
        """
        self.point = point
        self.type_desc = type_desc
        self.direction = direction
        self.shift = 0.0
        self.timestamp = 0.0

    def set_shift(self, shift):
        """
        Set the shift of the set point.
        """
        self.shift = shift

    def set_description(self, type_desc):
        """
        Set the description of the set point.
        """
        self.type_desc = type_desc

    def get_position_x(self):
        """
        Get the position of the set point.
        """
        shifted_position =  self.point + self.direction * self.shift
        # TODO: Make a shifted position along the centerline for the central setpoint
        return shifted_position[0]
    
    def get_position_y(self):
        """
        Get the position of the set point.
        """
        shifted_position =  self.point + self.direction * self.shift
        # TODO: Make a shifted position along the centerline for the central setpoint
        return shifted_position[1]
    
    def get_directional_point_x(self, minimal_shift=1.0):
        """
        Get the directional point of the set point.
        """
        return self.point[0] + self.direction[0] * minimal_shift
    def get_directional_point_y(self, minimal_shift=1.0):
        """
        Get the directional point of the set point.
        """
        return self.point[1] + self.direction[1] * minimal_shift

class LearningSetPoint(learning_velocity.LearningVelocity):

    def __init__(self, track_name):
        """
        Initialize the LearningSetPoint object with a track name.
        """
        super().__init__(track_name)
        self.setpoints = []

    def resample_path(self, centerline, max_velocity, coefficient, dt=0.01):
        """
        Resample a path of 2D points to move with a velocity that linearly depends on curvature and fixed update rate.

        Args:
            points (list of tuple): List of (x, y) points.
            velocity (float): Desired constant velocity (units/second).
            dt (float): Time step between updates (seconds), default 0.01 for 100Hz.

        Returns:
            list of tuple: Resampled (x, y) points.
        """


        if coefficient < 0.0:
            raise Exception("Coefficient must be positive")
        if max_velocity < 0.0:
            raise Exception("Max velocity must be positive")


        curvatures = self.curvature_of_centerline(centerline)

        threshold = 0.01

        turn_series = []
        brake_series = []

        for idx in range(len(curvatures)):
            if idx == 0:
                dx = centerline[1][0] - centerline[0][0]
                dy = centerline[1][1] - centerline[0][1]
                direction = np.array([dx, dy]) # Direction of the centerline
                direction = direction / np.linalg.norm(direction)
                self.setpoints.append(SetPoint(centerline[0], direction)) # Start point
                self.setpoints[-1].set_description("Speed")
                continue
            dx = centerline[idx][0] - centerline[idx - 1][0]
            dy = centerline[idx][1] - centerline[idx - 1][1]
            perpendicular = np.array([dy, -dx]) # Perpendicular to the centerline
            perpendicular = perpendicular / np.linalg.norm(perpendicular)
            direction = np.array([dx, dy]) # Direction of the centerline
            direction = direction / np.linalg.norm(direction)
            if (curvatures[idx] > threshold or curvatures[idx] < -threshold) and curvatures[idx - 1] * curvatures[idx] > 0:
                turn_series.append(SetPoint(centerline[idx], perpendicular))
                if len(brake_series) > 7:
                    third_index = len(brake_series) // 3
                    self.setpoints.append(brake_series[third_index]) # Speed point
                    self.setpoints[-1].set_description("Speed")
                    self.setpoints.append(brake_series[third_index*2]) # Brake point
                    self.setpoints[-1].set_description("Brake")
                    
                brake_series.clear()
            else:
                if len(turn_series) > 2:
                    self.setpoints.append(turn_series[0]) # Entry point
                    self.setpoints[-1].set_description("Entry")                    
                if len(turn_series) > 1:
                    # Add mid point                      
                    mid_index = len(turn_series) // 2
                    self.setpoints.append(turn_series[mid_index]) # Mid point
                    self.setpoints[-1].set_description("Apex")
                if len(turn_series) > 2:
                    self.setpoints.append(turn_series[-1]) # Exit point
                    self.setpoints[-1].set_description("Exit")
                turn_series.clear()
                brake_series.append(SetPoint(centerline[idx], direction))
        
        self.setpoints.append(SetPoint(centerline[idx], direction)) # Finish point
        self.setpoints[-1].set_description("Brake")

        velocities = max_velocity - (coefficient * np.array(curvatures))
        velocities = np.maximum(velocities, 3)

        points = np.array(centerline)
        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cum_distances = np.insert(np.cumsum(distances), 0, 0)
        total_distance = cum_distances[-1]

        step_distancies = velocities * dt

        resampled_points = []

        s = cum_distances
        x_interp = interp1d(s, points[:, 0], kind='linear')
        y_interp = interp1d(s, points[:, 1], kind='linear')
        v_interp = interp1d(s, velocities, kind='linear')

        resampled_points = []
        s_pos = 0.0

        while s_pos < s[-1]:
            x = x_interp(s_pos)
            y = y_interp(s_pos)
            resampled_points.append((x, y))

            v = v_interp(s_pos)
            s_pos += v * dt

        # Ensure the last point is included
        resampled_points.append((points[-1, 0], points[-1, 1]))

        return resampled_points
    
    def trajectory_update(self, velocity=15.0, coefficient = 0.0):
        trajectory = self.resample_path(self.centerline, velocity, coefficient)
        self.save_trajectory(trajectory)
        return float(len(trajectory))/100.0
    
    def plot_setpoints(self):
        """
        Plot the centerline with inline and outline borders, and mark the set points with stars.
        """
        # Extract centerline points
        centerline = np.array(self.centerline)
        x, y = centerline[:, 0], centerline[:, 1]

        # Plot the centerline
        plt.plot(x, y, label="Centerline", color="blue")

        # Plot inline and outline borders using self.outer and self.inner
        outer = np.array(self.outer)
        inner = np.array(self.inner)
        outer_x, outer_y = outer[:, 0], outer[:, 1]
        inner_x, inner_y = inner[:, 0], inner[:, 1]
        plt.plot(outer_x, outer_y, label="Outer Border", color="green", linestyle="--")
        plt.plot(inner_x, inner_y, label="Inner Border", color="red", linestyle="--")

        # Plot set points
        setpoint_x = [sp.get_position_x() for sp in self.setpoints]
        setpoint_y = [sp.get_position_y() for sp in self.setpoints]
        plt.scatter(setpoint_x, setpoint_y, label="Set Points", color="orange", marker="*")
        # Annotate each set point with its type description
        for sp in self.setpoints:
            plt.text(sp.get_position_x(), sp.get_position_y(), sp.type_desc, fontsize=8, color="black", ha='center', va='center')

        spline_setpoint_x = []
        spline_setpoint_y = []

        for each in self.setpoints:
            spline_setpoint_x.append(each.get_position_x())
            spline_setpoint_y.append(each.get_position_y())
            if each.type_desc == "Speed" or each.type_desc == "Brake":
                # Add the directional point for speed and brake setpoints
                spline_setpoint_x.append(each.get_directional_point_x())
                spline_setpoint_y.append(each.get_directional_point_y())
        
        tck, u = splprep([spline_setpoint_x, spline_setpoint_y], s=0)
        u_fine = np.linspace(0, 1, 5000)
        x_smooth, y_smooth = splev(u_fine, tck)
        plt.plot(x_smooth, y_smooth, 'r-', label='Smooth Spline')

        # Add labels and legend
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Centerline and Set Points")
        plt.legend()
        plt.grid(True)
        plt.axis("equal")

        # Show the plot
        plt.show()
