#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning
from source.learning_velocity import LearningVelocity
from source.learning_setpoint import LearningSetPoint
import random

if __name__ == "__main__":

    obj = LearningSetPoint("YasMarina")
    laptime = obj.trajectory_update(velocity=10, coefficient=100)
    
    obj.plot_setpoints()
    
