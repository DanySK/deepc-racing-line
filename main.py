#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")

import DeePC.source.deepc_tracking as deepc_tracking
import DeePC.source.graph as graph

import source.learning_engine as LR

if __name__ == "__main__":
    learn = LR.Learning_engine(
        middle_line="Lissajous",
        road_width=15.0,
    )
    trajectory = learn.trajectory_generation()
    print(trajectory)
    exit()
    N = 50
    parameters = {
        "Q": [1, 1, 1, 100],
        "R": [0.0, 0.0],
        "prediction_horizon": 8,
        "algorithm": "deepcc",
        "save_folder": "results_circle_time",
        "lambda_g": 10.0 * float(N) / 100.0,
        "lambda_y": [2e2] * 4,
        "N": N,
        "track_upper_bound": 25.0,
        "max_tracking_error": 1.0,
        "Lissajous_circle_time": 5000,
    }
    obj = deepc_tracking.DEEPC_Tracking(parameters)
    temp = obj.trajectory_tracking()
    rss = obj.rss
    print("rss:", rss)

    if False:
        colormap = {
            4500: '#FAE755',        
            4250: '#A3D65A',
            4000: '#56AC82',
            3750: '#48948B',
            3500: '#417B8C',
            3250: '#404884',
            3000: '#3E1350',
        }

        visual_params = {
            "name": "∞-shape tracking with laptime limit",
            "ymin": -110,
            "ymax": 110,
            "vehicle_length": 5,
            "vehicle_width": 2,
            "nice_pic": False,
        }
        animation_obj = graph.graph_compete(visual_params)
        animation_obj.add_state_path(temp, colormap[3000], shift= 0, name=str(int(3000/100))+'s.')
        animation_obj.add_state_landscape(obj.trajectory)
        animation_obj.compression(10)
        animation_obj.generate_gif(name='img/Animation1.gif')

        print("hello")
