import DeePC.source.graph as graph
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class graph_swarm(graph.graph_follow):

    def __generate_graphics(self, name: str = 'picture_at.png', animation: bool = False, moment: float = 100.0):
        if len(self.path) == 0:
            raise Exception("There is no path to plot.")
        if self.nice_pic:
            fig, ax = plt.subplots(figsize=(7, 4))
        else:
            fig, ax = plt.subplots()
        for each in self.aux:
            if len(each[0]) != len(self.path[0][0]):
                raise Exception("The aux charts must have the same length")
        
        def plot_vehicle(ax, x, y, theta, color, name):
            # Define vehicle points
            vehicle_points = np.array([[-self.vehicle_length/2,
                                        -self.vehicle_width/2],
                                       [self.vehicle_length/2,
                                        -self.vehicle_width/2],
                                       [self.vehicle_length/2,
                                        self.vehicle_width/2],
                                       [-self.vehicle_length/2,
                                        self.vehicle_width/2],
                                       [-self.vehicle_length/2,
                                        -self.vehicle_width/2]])

            # Rotation matrix
            rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                                        [np.sin(theta), np.cos(theta)]])

            # Rotate vehicle points
            rotated_points = np.dot(vehicle_points, rotation_matrix.T)

            # Translate vehicle points to given position
            translated_points = rotated_points + np.array([x, y])

            # Plot vehicle
            ax.plot(translated_points[:, 0], translated_points[:, 1], color, label=name)

        def plot_path(ax, path, frame_end, color):
            if frame_end == 0:
                return
            path_transposed = path.T.tolist()
            ax.plot(path_transposed[0][0:frame_end],
                    path_transposed[1][0:frame_end], color, linewidth=self.path_thickness)
            
        def plot_aux(ax, aux, line_type):
            aux_transposed = aux.T.tolist()
            ax.plot(aux_transposed[0],
                    aux_transposed[1], line_type, linewidth=self.path_thickness)

        def update(frame):
            ax.clear()
            limits = plt.axis('equal')
            self.moving_win(self.path[0][0][frame])
            ax.set_xlim(self.xmin, self.xmax, auto=False)
            ax.set_ylim(self.ymin, self.ymax, auto=False)
            
            ax.set_xlabel('X, m')
            ax.set_ylabel('Y, m')
            if self.nice_pic:
                plt.tight_layout(rect=[0, 0, 1, 0.98])
                ax.set_title(self.name)
            else:
                ax.set_title(self.name, fontsize=10)
            ax.grid()
            for each in self.path:
                if frame > each[2]:
                    if frame < len(each[0])+each[2]:
                        plot_vehicle(ax, *each[0][frame-each[2]], each[1], each[3])
                        plot_path(ax, each[0], frame-each[2], each[1])
                    else:
                        plot_vehicle(ax, *each[0][-1], each[1], each[3])
                        plot_path(ax, each[0], len(each[0])-1, each[1])
            for each in self.aux:
                if frame > each[2]:
                    if frame < len(each[0]):
                        plot_aux(ax, each[0][frame-each[2]], each[1])
                    else:
                        plot_aux(ax, each[0][-1], each[1])
            for each in self.landscape:
                plot_aux(ax, each[0], each[1])
            ax.legend()
        frames = len(self.path[0][0])
        if animation:
            ani = FuncAnimation(fig, update, frames=frames,
                                interval=0, repeat=False)
            ani.save(name, writer='pillow', fps=24, dpi=300)
        else:
            moment_at = int(float(len(self.path[0][0])) * moment / 100.0)
            update(moment_at)
            plt.savefig(name)    