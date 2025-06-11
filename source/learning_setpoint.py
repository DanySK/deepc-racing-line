import learning_engine
import learning_velocity
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt
import source.setpoint as sp
from deprecated import deprecated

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

class LearningSetPoint(learning_engine.Abstract_Learning):

    def curvature_of_centerline(self, centerline):
        """
        Calculate the curvature of a given centerline.
        This function computes the curvature at each segment of a centerline, which is represented
        as a list of 2D points. The curvature is calculated based on the change in heading angle
        between consecutive segments, normalized by the segment length. The function ensures that
        the heading angle differences are adjusted to account for angle wrapping.
        Parameters:
            centerline (list of tuples): A list of 2D points (x, y) representing the centerline.
        Returns:
            list of float: A list of curvature values for each segment of the centerline. The first
            and last curvature values are set to 0.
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

    def __init__(self, track_name):
        """
        Initializes the learning setpoint object with the specified track name and default parameters.
        Args:
            track_name (str): The name of the track for which the setpoints and trajectory will be generated.
        Attributes:
            setpoints (list): A list to store the generated setpoints.
            curvature_threshold (float): The threshold for curvature to distinguish between straight and curved segments.
            minimal_straight_length (int): The minimum length of a straight segment to be considered valid.
            minimal_velocity (float): The minimum velocity for the trajectory.
            initial_velocity (float): The initial velocity to be optimized.
            frequency (float): The frequency at which the trajectory is sampled.
            is_setpoints_generated (bool): Flag indicating whether the setpoints have been generated.
            is_path_generated (bool): Flag indicating whether the path has been generated.
            is_trajectory_generated (bool): Flag indicating whether the trajectory has been generated.
        """
        
        super().__init__(track_name)
        self.setpoints = []
        self.curvature_threshold = 0.01
        self.minimal_straight_length = 7
        self.minimal_velocity = 10.0
        self.initial_velocity = 10.0 # Variable to be optimized
        self.frequency = 100.0
        self.laptime = 0.0
        self.is_setpoints_generated = False
        self.is_path_generated = False
        self.is_trajectory_generated = False
        self.is_error = False

    def generate_setpoints(self):
        """
        Generates a sequence of setpoints based on the curvature of the centerline.
        This method processes the centerline and its curvature to generate a series of 
        setpoints for a vehicle's trajectory. The setpoints include straight-line speed 
        points, braking points, and cornering points (entry, apex, and exit). The method 
        ensures that the setpoints are generated only once unless explicitly cleared.
        Steps:
        1. Clears existing setpoints if they are already generated.
        2. Computes the curvature of the centerline.
        3. Iterates through the curvature data to identify straight and cornering segments.
        4. Adds appropriate setpoints for straight-line speed, braking, and cornering 
           (entry, apex, and exit) based on curvature thresholds and segment lengths.
        5. Calculates safe timestamps for each setpoint based on distance and minimal velocity.
        Attributes:
            self.centerline (list): The centerline of the track as a list of points.
            self.curvature_threshold (float): The threshold to determine significant curvature.
            self.minimal_straight_length (int): The minimum length of a straight segment.
            self.minimal_velocity (float): The minimal velocity used for timestamp calculation.
            self.setpoints (list): A list to store the generated setpoints.
            self.is_setpoints_generated (bool): A flag indicating whether setpoints are already generated.
        Raises:
            ValueError: If the centerline or curvature data is invalid.
        Returns:
            None
        """

        if self.is_setpoints_generated == True:
            self.setpoints.clear()
            print("Setpoints cleared.")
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

                    self.setpoints.append(sp.Straight_SetPoint(crl[speed_index], crl[speed_index+1], "Speed")) # Speed point
                    self.setpoints.append(sp.Straight_SetPoint(crl[brake_index], crl[brake_index+1], "Brake")) # Brake point
                brake_series.clear()

            else:
                if len(turn_series) > 2:
                    self.setpoints.append(sp.Corner_SetPoint(crl[turn_series[0]-1], crl[turn_series[0]], "Entry")) # Entry point
                if len(turn_series) > 1:
                    # Add mid point                      
                    mid_index = turn_series[len(turn_series) // 2]
                    self.setpoints.append(sp.Corner_SetPoint(crl[mid_index], crl[mid_index+1], "Apex")) # Mid point
                if len(turn_series) > 2:
                    self.setpoints.append(sp.Corner_SetPoint(crl[turn_series[-1]], crl[turn_series[-1]+1], "Exit")) # Exit point
                turn_series.clear()
                brake_series.append(idx)
        
        self.setpoints.append(sp.Straight_SetPoint(crl[idx-1], crl[idx], "Brake")) # Finish point
        for idx, each in enumerate(self.setpoints):
            if not idx == 0:
                distance = np.linalg.norm(np.array([self.setpoints[idx].get_position_x(), self.setpoints[idx].get_position_y()]) - np.array([self.setpoints[idx-1].get_position_x(), self.setpoints[idx-1].get_position_y()]))
                time = distance / self.minimal_velocity
                self.setpoints[idx].set_safe_timestamp(time)
                
        self.is_setpoints_generated = True

    def generate_path(self):
        """
        Generates a smooth path based on the setpoints using spline interpolation.
        This method uses the setpoints to create a smooth path by interpolating 
        their positions with a spline. If the setpoints have not been generated 
        prior to calling this method, an exception is raised. The generated path 
        is stored as a numpy array in the `self.path` attribute.
        Raises:
            Exception: If setpoints have not been generated before calling this method.
        Attributes:
            self.path (np.ndarray): A 2D numpy array containing the x and y coordinates 
                                    of the generated smooth path.
            self.is_path_generated (bool): Set to True after the path is successfully generated.
        """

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
        Plots the generated path along with set points, borders, and annotations.
        This method visualizes the path, set points, and the inner and outer borders
        of the area. It raises an exception if the path has not been generated prior
        to calling this method.
        Raises:
            Exception: If the path has not been generated (`self.is_path_generated` is False).
        The plot includes:
            - The path, displayed as a blue line.
            - Set points, displayed as orange star markers, annotated with their descriptions.
            - Outer and inner borders, displayed as green and red dashed lines, respectively.
        The plot is labeled with axes titles, a legend, and a grid, and it ensures
        equal scaling for both axes.
        Note:
            This method uses the `matplotlib.pyplot` library for plotting.
        """
        
        if self.is_path_generated == False:
            raise Exception("Path must be generated before plotting.")
        
        # Plot the path
        plt.plot(self.path[0], self.path[1], label="Path", color="blue")

        # Optionally plot the simulation result if available
        if False:
            x_plot = []
            y_plot = []
            for each in self.simulation_results:
                x_plot.append(each.x)
                y_plot.append(each.y)
            plt.plot(x_plot, y_plot, label="Simulation Result", color="purple", linewidth=2, alpha=0.7)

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

    def resample_path_segment(self, segment: np.ndarray, duration: float, initial_velocity: float) -> np.ndarray:
        """
        Resample a given path segment to match a specified duration and initial velocity.
        This function adjusts the sampling of a path segment such that the resulting
        path adheres to a desired duration and initial velocity, while maintaining
        smooth transitions between points.
        Args:
            segment (np.ndarray): A 2D array of shape (N, D) representing the path segment,
                                  where N is the number of points and D is the dimensionality
                                  of each point.
            duration (float): The desired duration for traversing the path segment (in seconds).
            initial_velocity (float): The initial velocity at the start of the path segment.
        Returns:
            tuple:
                - np.ndarray: A 2D array of shape (M, D) representing the resampled path segment,
                              where M is the number of resampled points.
                - float: The final velocity at the end of the path segment.
        Notes:
            - The function computes the cumulative arc length of the input segment and uses
              kinematic equations to determine the desired arc lengths at each resampled point.
            - Linear interpolation is performed between points in the original segment to
              compute the resampled points.
            - The `self.frequency` attribute is used to determine the number of samples
              based on the desired duration.
        """
        
        # Compute cumulative arc length
        deltas = np.diff(segment, axis=0)
        segment_lengths = np.linalg.norm(deltas, axis=1)
        arc_lengths = np.insert(np.cumsum(segment_lengths), 0, 0)

        total_length = arc_lengths[-1]

        acceleration = 2.0 * (total_length - initial_velocity * duration) / (duration ** 2)
        final_velocity = initial_velocity + acceleration * duration
        num_samples = int(duration * self.frequency)

        desired_lengths = []
        for i in range(num_samples):
            instant_length = initial_velocity * i / self.frequency + 0.5 * acceleration * (i / self.frequency) ** 2
            desired_lengths.append(instant_length)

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
        
        return np.array(resampled), final_velocity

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

        instant_velocity = self.initial_velocity

        for i in range(len(matched_indices) - 1):
            idx_start = int(matched_indices[i])
            idx_end = int(matched_indices[i + 1])

            segment = self.path.T[idx_start:idx_end+1]

            duration = self.setpoints[i+1].timestamp
            
            resampled_segment, instant_velocity = self.resample_path_segment(segment, duration, instant_velocity)
            result.append(resampled_segment)

        # Add final setpoint to close path
        result.append(self.path.T[matched_indices[-1]][None, :])

        self.trajectory = np.vstack(result)
        self.is_trajectory_generated = True

    def trajectory_update(self):
        """
        Updates the trajectory by generating a new path, creating a trajectory based on the path,
        saving the trajectory, and returning the trajectory length as a scaled float.
        This method performs the following steps:
        1. Generates a new path using `generate_path`.
        2. Creates a trajectory based on the generated path using `generate_trajectory`.
        3. Saves the generated trajectory using `save_trajectory`.
        4. Returns the length of the trajectory divided by 100.0 as a float.
        Returns:
            float: The length of the trajectory divided by 100.0.
        """

        self.generate_path()
        self.generate_trajectory()
        self.save_trajectory(self.trajectory)
        self.laptime = float(len(self.trajectory))/self.frequency
        return self.laptime
    
    @deprecated
    def velocity_optimization_vector(self):
        self.generate_setpoints()
        vector = [self.initial_velocity]
        for idx, each in enumerate(self.setpoints):
            if idx == 0:
                continue
            vector.append(each.timestamp)
        return vector
    
    @deprecated
    def trajectory_random_update(self):
        self.generate_setpoints()
        
        for each in self.setpoints:
            each.set_random_shift()        
        self.generate_path()
        self.generate_trajectory()
        self.save_trajectory(self.trajectory)
        return float(len(self.trajectory))/100.0
    
