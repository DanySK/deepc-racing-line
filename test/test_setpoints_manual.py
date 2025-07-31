import os 
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

source_root = os.path.join(project_root, "source")
if source_root not in sys.path:
    sys.path.insert(0, source_root)

from source.old_velocity_setpoint import Velocity_SetPoint
import numpy as np

radius = 50.0
center_x = 0.0
center_y = 0.0
num_samples = 5000

angles = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)
x = center_x + radius * np.cos(angles)
y = center_y + radius * np.sin(angles)
centerline = list(zip(x, y))

def test_donate_track_negative_distance_from_start():

    try:
        test_obj = Velocity_SetPoint(centerline, -1.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
        assert False, "Expected ValueError for negative distance_from_start"
    except ValueError as e:
        assert str(e) == "Distance from start cannot be negative."

def test_donate_track_zero_distance_from_start():
    test_obj = Velocity_SetPoint(centerline, 0.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
       
def test_donate_track_beyond_the_centerline():
    # The length of the centerline is 2 * pi * radius
    try:
        test_obj = Velocity_SetPoint(centerline, 2*np.pi*radius + 1.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
        assert False, "Expected ValueError for distance_from_start exceeding centerline length"
    except ValueError as e:
        assert str(e) == f"Distance from start cannot exceed the length of the centerline."

def test_zero_velocity():

    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    try:
        test_obj.update()
        assert False, "Expected ValueError for zero velocity"
    except ValueError as e:
        assert str(e) == "Velocity must be a positive value."

def test_set_zero_velocity():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    try:
        test_obj.set_basic_velocity(0.0)
        test_obj.update()
        assert False, "Expected ValueError for zero velocity"
    except ValueError as e:
        assert str(e) == "Velocity must be a positive value."

def test_negative_velocity():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    try:
        test_obj.set_basic_velocity(-50.0)
        test_obj.update()
        assert False, "Expected ValueError for negative velocity"
    except ValueError as e:
        assert str(e) == "Velocity must be a positive value."

def test_positive_velocity():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    test_obj.set_basic_velocity(50.0)
    test_obj.update()
    pos = test_obj.get_position()

def test_maximum_velocity():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    try:
        test_obj.set_basic_velocity(150.0)
        test_obj.update()
        assert False, "Expected ValueError for velocity exceeding maximum"
    except ValueError as e:
        assert str(e) == "Velocity is too high. Maximum allowed is 100.0."

def test_get_distance_from_start():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    test_obj.set_basic_velocity(50.0)
    test_obj.set_shift(2.0, direct=True)  # No shift
    test_obj.update()
    distance = test_obj.get_distance_from_start()
    assert distance == 12.0, f"Expected distance from start to be 10.0, got {distance}"

def test_get_subpoint():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    test_obj.set_basic_velocity(50.0)
    test_obj.set_shift(2.0, direct=True)  # Small shift
    test_obj.update()
    subpoint = test_obj.get_subpoint()
    assert isinstance(subpoint, np.ndarray), "Subpoint should be a numpy array"
    assert len(subpoint) == 2, "Subpoint should have two coordinates (x, y)"

def test_get_position_without_update():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    test_obj.set_basic_velocity(50.0)
    try:
        pos = test_obj.get_position()
        assert False, "Expected ValueError for position without update"
    except ValueError as e:
        assert str(e) == "After change, set-point has not been updated. Call update() first."

def test_get_subpoint_without_update():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    test_obj.set_basic_velocity(50.0)
    try:
        subpoint = test_obj.get_subpoint()
        assert False, "Expected ValueError for subpoint without update"
    except ValueError as e:
        assert str(e) == "After change, set-point has not been updated. Call update() first."

def test_get_distance_without_update():
    test_obj = Velocity_SetPoint(centerline, 10.0, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)
    test_obj.set_basic_velocity(50.0)
    try:
        distance = test_obj.get_distance_from_start()
        assert False, "Expected ValueError for distance without update"
    except ValueError as e:
        assert str(e) == "After change, set-point has not been updated. Call update() first."

       