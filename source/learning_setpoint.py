import learning_engine
import learning_velocity
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt
import source.setpoint as sp

class SetPoint:
    """
    Class to handle the set point for a given track.
    """

    def __init__(self, point, direction, type_desc='None', straight: list = []):
        """
        Initialize the SetPoint object with a track name.
        """
        self.point = point
        self.type_desc = type_desc
        self.direction = direction
        self.shift = 0.0
        self.timestamp = 0.0
        self.straight = straight if straight else None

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
        self.curvature_threshold = 0.01
        self.minimal_straight_length = 7 #Int: number of points
        self.minimal_velocity = 10.0
        self.frequency = 100.0
        self.is_setpoints_generated = False
        self.is_path_generated = False
        self.is_trajectory_generated = False

    def generate_setpoints(self):
        crl = self.centerline
        curvatures = self.curvature_of_centerline(crl)       

        turn_series = []
        brake_series = []

        for idx in range(len(curvatures)):
            if idx == 0:
                # First point
                first = sp.Straight_SetPoint(crl[0], crl[1], "Speed")
                self.setpoints.append(first) # Start point
                continue
            if (curvatures[idx] > self.curvature_threshold or curvatures[idx] < -self.curvature_threshold) and curvatures[idx - 1] * curvatures[idx] > 0:
                turn_series.append(idx)

                if len(brake_series) > self.minimal_straight_length:
                    speed_index = brake_series[len(brake_series) // 3]
                    brake_index = brake_series[len(brake_series) // 3 * 2]

                    self.setpoints.append(sp.Corner_SetPoint(crl[speed_index], crl[speed_index+1], "Speed")) # Speed point
                    self.setpoints.append(sp.Corner_SetPoint(crl[brake_index], crl[brake_index+1], "Brake")) # Brake point
                brake_series.clear()

            else:
                if len(turn_series) > 2:
                    self.setpoints.append(sp.Corner_SetPoint(crl[turn_series[0]-1], crl[turn_series[0]], "Entry")) # Entry point
                if len(turn_series) > 1:
                    # Add mid point                      
                    mid_index = turn_series[len(turn_series) // 2]
                    self.setpoints.append(sp.Corner_SetPoint(crl[mid_index], crl[mid_index+1], "Apex")) # Mid point
                if len(turn_series) > 2:
                    self.setpoints.append(sp.Corner_SetPoint(crl[turn_series[-1]], crl[turn_series[-1]+1], "Exit")) # Entry point
                turn_series.clear()
                brake_series.append(idx)
        
        self.setpoints.append(sp.Straight_SetPoint(crl[idx-1], crl[idx], "Brake")) # Finish point
        for idx, each in enumerate(self.setpoints):
            if not idx == 0:
                distance = np.linalg.norm(np.array([self.setpoints[idx].get_position_x(), self.setpoints[idx].get_position_y()]) - np.array([self.setpoints[idx-1].get_position_x(), self.setpoints[idx-1].get_position_y()]))
                time = distance / self.minimal_velocity
                self.setpoints[idx].set_shift(0.0, time)
                
        self.is_setpoints_generated = True

    def generate_path(self):
        spline_setpoint_x = []
        spline_setpoint_y = []

        if self.is_setpoints_generated == False:
            raise Exception("Setpoints must be generated before generating the path.")
        for each in self.setpoints:
            spline_setpoint_x.append(each.get_position_x())
            spline_setpoint_y.append(each.get_position_y())
            if not each.description == "Apex":
                # Add the directional point for speed and brake setpoints
                spline_setpoint_x.append(each.get_directional_subpoint_x())
                spline_setpoint_y.append(each.get_directional_subpoint_y())
        
        tck, u = splprep([spline_setpoint_x, spline_setpoint_y], s=0)
        u_fine = np.linspace(0, 1, 5000)
        x_smooth, y_smooth = splev(u_fine, tck)
        self.path = np.array([x_smooth, y_smooth])
        self.is_path_generated = True

    def plot_path(self):
        """
        Plot the path of the set points.
        """
        if self.is_path_generated == False:
            raise Exception("Path must be generated before plotting.")
        
        # Plot the path
        plt.plot(self.path[0], self.path[1], label="Path", color="blue")

        # Plot set points
        setpoint_x = [sp.get_position_x() for sp in self.setpoints]
        setpoint_y = [sp.get_position_y() for sp in self.setpoints]
        plt.scatter(setpoint_x, setpoint_y, label="Set Points", color="orange", marker="*")
        # Annotate each set point with its type description
        for sp in self.setpoints:
            plt.text(sp.get_position_x(), sp.get_position_y(), sp.description, fontsize=8, color="black", ha='center', va='center')

        # Plot inline and outline borders using self.outer and self.inner
        outer = np.array(self.outer)
        inner = np.array(self.inner)
        outer_x, outer_y = outer[:, 0], outer[:, 1]
        inner_x, inner_y = inner[:, 0], inner[:, 1]
        plt.plot(outer_x, outer_y, label="Outer Border", color="green", linestyle="--")
        plt.plot(inner_x, inner_y, label="Inner Border", color="red", linestyle="--")

        # Add labels and legend
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Path of Set Points")
        plt.legend()
        plt.grid(True)
        plt.axis("equal")

        # Show the plot
        plt.show()

    def generate_trajectory(self):
        """
        Generate the trajectory of the set points.
        """
        if self.is_path_generated == False:
            raise Exception("Path must be generated before generating the trajectory.")
        
        # Generate trajectory
        trajectory = []

        
    

    def trajectory_update(self, velocity=15.0, coefficient = 0.0):
        trajectory = self.resample_path(self.centerline, velocity, coefficient)
        self.save_trajectory(trajectory)
        return float(len(trajectory))/100.0
    

    def resample_path_segment(self, segment: np.ndarray, num_samples: int) -> np.ndarray:
        """
        Resample a path segment to a fixed number of points based on arc length.
        """
        # Compute cumulative arc length
        deltas = np.diff(segment, axis=0)
        segment_lengths = np.linalg.norm(deltas, axis=1)
        arc_lengths = np.insert(np.cumsum(segment_lengths), 0, 0)

        total_length = arc_lengths[-1]
        desired_lengths = np.linspace(0, total_length, num_samples)

        resampled = [segment[0]]
        j = 1
        for dl in desired_lengths[1:]:
            # Advance until arc_lengths[j] > dl
            while j < len(arc_lengths) and arc_lengths[j] < dl:
                j += 1
            if j >= len(segment):
                resampled.append(segment[-1])
                continue

            # Interpolate between segment[j-1] and segment[j]
            t = (dl - arc_lengths[j-1]) / (arc_lengths[j] - arc_lengths[j-1] + 1e-8)
            p = (1 - t) * segment[j-1] + t * segment[j]
            resampled.append(p)
        
        return np.array(resampled)


    def generate_trajectory(self):
        """
        Generate points along a nonlinear path using X-Y setpoints with time delays, sampled at constant velocity.
        
        Args:
            path (np.ndarray): Nx2 or Nx3 array of path points.
            setpoints_xy (list): List of X-Y (or X-Y-Z) coordinates marking waypoints.
            delays (list): List of time durations (s) between setpoints.
            frequency (float): Desired output frequency (Hz), default is 100.

        Returns:
            np.ndarray: Resampled path at constant velocity between setpoints.
        """

        if self.is_path_generated == False:
            raise Exception("Path must be generated before generating the trajectory.")

        # Match setpoints to closest indices on the path
        matched_indices = []
        for each in self.setpoints:
            position = each.get_nd_position()
            distances = np.linalg.norm(self.path.T - position, axis=1)
            matched_index = np.argmin(distances)
            matched_indices.append(matched_index)

        result = []

        for i in range(len(matched_indices) - 1):
            idx_start = int(matched_indices[i])
            idx_end = int(matched_indices[i + 1])

            segment = self.path.T[idx_start:idx_end+1]

            duration = self.setpoints[i+1].timestamp
            num_samples = int(duration * self.frequency)
            
            resampled_segment = self.resample_path_segment(segment, num_samples)
            result.append(resampled_segment)

        # Add final setpoint to close path
        result.append(self.path.T[matched_indices[-1]][None, :])

        self.trajectory = np.vstack(result)
        self.is_trajectory_generated = True

    def trajectory_update(self):
        self.generate_setpoints()
        self.generate_path()
        self.generate_trajectory()
        self.save_trajectory(self.trajectory)
        return float(len(self.trajectory))/100.0
