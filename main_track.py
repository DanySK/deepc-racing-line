#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
import random

if __name__ == "__main__":
    if True:
        obj = LearningVelocity("YasMarina")
        for i in range(100):
            velocity_param = random.uniform(10, 50)
            coefficient_param = random.uniform(100, 1000)
            laptime = obj.trajectory_update(velocity=velocity_param, coefficient=coefficient_param)
            obj.run_simulation(track_upper_bound=25.0)
            is_on_track = obj.is_trajectory_on_the_track()
            obj.add_visualization_list(is_on_track)

        obj.learning_visualization()
    
