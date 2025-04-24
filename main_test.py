#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
from source.learning_setpoint import LearningSetPoint
import random

if __name__ == "__main__":

    obj = LearningSetPoint("IMS")
    obj.curvature_threshold = 0.001
    obj.minimal_straight_length = 20
    obj.minimal_velocity =60.0
    obj.trajectory_update()
    obj.run_simulation(track_upper_bound=100.0)
    obj.add_visualization_list(True)
    obj.learning_visualization()

    
