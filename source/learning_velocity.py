import learning_engine
import numpy as np
from scipy.interpolate import interp1d

class LearningVelocity(learning_engine.Abstract_Learning):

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
            curvatures.append(np.abs(curvature))
        curvatures.append(0)

        return curvatures
    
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
    
    
    