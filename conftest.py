import pytest
import os
import numpy as np

print("Running conftest.py")
radius = 50.0
eta = 0.2
preambula1 = "import os\nimport sys\nproject_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))\nif project_root not in sys.path:\n    sys.path.insert(0, project_root)\n\nsource_root = os.path.join(project_root, 'source')\nif source_root not in sys.path:\n    sys.path.insert(0, source_root)\n\nfrom source.old_velocity_setpoint import Velocity_SetPoint\nimport numpy as np\nradius = 50.0\ncenter_x = 0.0\ncenter_y = 0.0\nnum_samples = 5000\nangles = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)\nx = center_x + radius * np.cos(angles)\ny = center_y + radius * np.sin(angles)\ncenterline = list(zip(x, y))\nlength_of_centerline = sum(np.linalg.norm(np.array(centerline[i]) - np.array(centerline[i - 1])) for i in range(1, len(centerline)))\n\n"
# Counterclock circle centerline generation
preambula2 = "import os\nimport sys\nproject_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))\nif project_root not in sys.path:\n    sys.path.insert(0, project_root)\n\nsource_root = os.path.join(project_root, 'source')\nif source_root not in sys.path:\n    sys.path.insert(0, source_root)\n\nfrom source.old_velocity_setpoint import Velocity_SetPoint\nimport numpy as np\nradius = 50.0\ncenter_x = 0.0\ncenter_y = 0.0\nnum_samples = 5000\nangles = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)\nx = center_x + radius * np.cos(-angles)\ny = center_y + radius * np.sin(-angles)\ncenterline = list(zip(x, y))\nlength_of_centerline = sum(np.linalg.norm(np.array(centerline[i]) - np.array(centerline[i - 1])) for i in range(1, len(centerline)))\n\n"

code1 = "    test_obj = Velocity_SetPoint(centerline, random_distance, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)\n    test_obj.set_basic_velocity(50.0)\n    test_obj.update()\n    pos = test_obj.get_position()\n    squared_distance = (pos[0] - center_x) ** 2 + (pos[1] - center_y) ** 2\n    assert np.isclose(squared_distance, radius ** 2, atol=1e-6), 'Distance from center is not equal to radius'"
code2 = "    test_obj = Velocity_SetPoint(centerline, random_distance, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)\n    test_obj.set_basic_velocity(50.0)\n    if random_shift + random_distance > length_of_centerline:\n        try:\n            test_obj.set_shift(random_shift, direct=True)\n            assert False, 'Expected ValueError for shift exceeding centerline length'\n        except ValueError as e:\n            assert str(e) == f'Directional shift cannot exceed the length of the centerline.'\n    elif random_shift + random_distance < 0.0:\n        try:\n            test_obj.set_shift(random_shift, direct=True)\n            assert False, 'Expected ValueError for negative distance from start'\n        except ValueError as e:\n            assert str(e) == 'Directional shift cannot result in a negative distance from start.'\n    else:\n        test_obj.set_shift(random_shift, direct=True)\n        test_obj.update()\n        pos = test_obj.get_position()\n        squared_distance = (pos[0] - center_x) ** 2 + (pos[1] - center_y) ** 2\n        assert np.isclose(squared_distance, radius ** 2, atol=1e-6), f'Distance from center is not equal to radius: {np.sqrt(squared_distance)}'"
code3 = "    test_obj = Velocity_SetPoint(centerline, random_distance, description='None', max_orthogonal_shift=random_width, max_velocity=100.0)\n    test_obj.set_basic_velocity(50.0)\n    if random_shift > random_width:\n        try:\n            test_obj.set_shift(random_shift)\n            assert False, 'Shift is too high. Maximum allowed is lower.'\n        except ValueError as e:\n            assert str(e) == 'Shift is too high. Maximum allowed is lower.'\n    elif random_shift < -random_width:\n        try:\n            test_obj.set_shift(random_shift)\n            assert False, 'Shift is too high. Maximum allowed is lower.'\n        except ValueError as e:\n            assert str(e) == 'Shift is too high. Maximum allowed is lower.'\n    else:\n        test_obj.set_shift(random_shift)\n        test_obj.update()\n        pos = test_obj.get_position()\n        squared_distance = (pos[0] - center_x) ** 2 + (pos[1] - center_y) ** 2\n        if squared_distance > (radius+random_width)**2:\n            assert False, f'Distance from center is not equal to radius.'\n        if squared_distance < (radius-random_width)**2:\n            assert False, f'Distance from center is not equal to radius.'"
code4 = "    test_obj = Velocity_SetPoint(centerline, random_distance, description='None', max_orthogonal_shift=random_width, max_velocity=100.0)\n    test_obj.set_basic_velocity(50.0)\n    test_obj.set_shift(random_direct_shift, direct=True)\n    if random_shift > random_width:\n        try:\n            test_obj.set_shift(random_shift)\n            assert False, 'Shift is too high. Maximum allowed is lower.'\n        except ValueError as e:\n            assert str(e) == 'Shift is too high. Maximum allowed is lower.'\n    elif random_shift < -random_width:\n        try:\n            test_obj.set_shift(random_shift)\n            assert False, 'Shift is too high. Maximum allowed is lower.'\n        except ValueError as e:\n            assert str(e) == 'Shift is too high. Maximum allowed is lower.'\n    else:\n        test_obj.set_shift(random_shift)\n        test_obj.update()\n        pos = test_obj.get_position()\n        squared_distance = (pos[0] - center_x) ** 2 + (pos[1] - center_y) ** 2\n        if squared_distance > (radius+random_width)**2:\n            assert False, f'Distance from center is not equal to radius.'\n        if squared_distance < (radius-random_width)**2:\n            assert False, f'Distance from center is not equal to radius.'"
code5 = "    test_obj = Velocity_SetPoint(centerline, random_distance, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)\n    test_obj.set_basic_velocity(50.0)\n    test_obj.set_shift(random_direct_shift, direct=True)\n    test_obj.set_shift(random_shift)\n    test_obj.update()\n    pos = test_obj.get_position()\n    sub = test_obj.get_subpoint()\n\n    azimut = np.arctan2(pos[1], pos[0])\n\n    ref_unit_vector = np.array([-np.sin(azimut), np.cos(azimut)])\n    sub_unit_vector = np.array([sub[0] - pos[0], sub[1] - pos[1]])\n    sub_unit_vector /= np.linalg.norm(sub_unit_vector)\n\n    if not np.isclose(ref_unit_vector[0], sub_unit_vector[0], atol=1e-2):\n        assert False, f'Subpoint is not in the same direction as the main point.'\n\n    if not np.isclose(ref_unit_vector[1], sub_unit_vector[1], atol=1e-2):\n        assert False, f'Subpoint is not in the same direction as the main point.'"
code6 = "    test_obj = Velocity_SetPoint(centerline, random_distance, description='None', max_orthogonal_shift=10.0, max_velocity=100.0)\n    test_obj.set_basic_velocity(50.0)\n    test_obj.set_shift(random_direct_shift, direct=True)\n    test_obj.set_shift(random_shift)\n    test_obj.update()\n    pos = test_obj.get_position()\n    sub = test_obj.get_subpoint()\n\n    azimut = np.arctan2(pos[1], pos[0])\n\n    ref_unit_vector = np.array([np.sin(azimut), -np.cos(azimut)])\n    sub_unit_vector = np.array([sub[0] - pos[0], sub[1] - pos[1]])\n    sub_unit_vector /= np.linalg.norm(sub_unit_vector)\n\n    if not np.isclose(ref_unit_vector[0], sub_unit_vector[0], atol=1e-2):\n        assert False, f'Subpoint is not in the same direction as the main point.'\n\n    if not np.isclose(ref_unit_vector[1], sub_unit_vector[1], atol=1e-2):\n        assert False, f'Subpoint is not in the same direction as the main point.'"


test_dir = os.path.join(os.path.dirname(__file__), "test")
test_file1 = os.path.join(test_dir, "test_setpoints_centerline_autogen.py")
test_file2 = os.path.join(test_dir, "test_setpoints_orthogonal_autogen.py")

# Clockwise circle centerline generation
with open(test_file1, "w") as f:
    f.write("# This file generated automatically!!!\n")
    f.write(preambula1 + "\n\n")
    for i in range(1000):
        f.write(f"def test_circle_centerline_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0, 2 * np.pi * radius - eta)}\n')
        f.write(code1+ "\n\n")
    for i in range(1000):
        f.write(f"def test_circle_direct_shift_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0, 2 * np.pi * radius - eta)}\n')
        f.write(f'    random_shift = {np.random.uniform(-0.5 * np.pi * radius, 0.5 * np.pi * radius)}\n')
        f.write(code2 + "\n\n")
    for i in range(1000):
        f.write(f"def test_donate_track_subpoint_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0.5 * np.pi * radius, 1.5 * np.pi * radius)}' + "\n")
        f.write(f'    random_direct_shift = {np.random.uniform(-0.5 * np.pi * radius, 0.5 * np.pi * radius)}' + "\n")
        f.write(f'    random_shift = {np.random.uniform(-10.0, 10.0)}' + "\n")
        f.write(code5 + "\n\n")

with open(test_file2, "w") as f:
    f.write("# This file generated automatically!!!\n")
    f.write(preambula1 + "\n\n")
    for i in range(3000):
        f.write(f"def test_circle_orthogonal_shift_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0, 2 * np.pi * radius - eta)}\n')
        f.write(f'    random_shift = {np.random.uniform(-20, 20)}\n')
        f.write(f'    random_width = {np.random.uniform(5, 30)}\n')
        f.write(code3 + "\n\n")
    for i in range(1000):
        f.write(f"def test_circle_orthogonal_shift_with_direct_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0.5 * np.pi * radius, 1.5 * np.pi * radius)}\n')
        f.write(f'    random_direct_shift = {np.random.uniform(-0.5 * np.pi * radius, 0.5 * np.pi * radius)}\n    random_shift = {np.random.uniform(-20, 20)}\n    random_width = {np.random.uniform(5, 30)}\n')
        f.write(code4 + "\n\n")

# Counterclockwise circle centerline generation
test_file1 = os.path.join(test_dir, "test_setpoints_counter_centerline_autogen.py")
test_file2 = os.path.join(test_dir, "test_setpoints_counter_orthogonal_autogen.py")
with open(test_file1, "w") as f:
    f.write("# This file generated automatically!!!\n")
    f.write(preambula2 + "\n\n")
    for i in range(1000):
        f.write(f"def test_circle_counter_centerline_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0, 2 * np.pi * radius - eta)}\n')
        f.write(code1+ "\n\n")
    for i in range(1000):
        f.write(f"def test_circle_counter_direct_shift_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0, 2 * np.pi * radius - eta)}\n')
        f.write(f'    random_shift = {np.random.uniform(-0.5 * np.pi * radius, 0.5 * np.pi * radius)}\n')
        f.write(code2 + "\n\n")
    for i in range(1000):
        f.write(f"def test_donate_track_subpoint_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0.5 * np.pi * radius, 1.5 * np.pi * radius)}' + "\n")
        f.write(f'    random_direct_shift = {np.random.uniform(-0.5 * np.pi * radius, 0.5 * np.pi * radius)}' + "\n")
        f.write(f'    random_shift = {np.random.uniform(-10.0, 10.0)}' + "\n")
        f.write(code6 + "\n\n")
with open(test_file2, "w") as f:
    f.write("# This file generated automatically!!!\n")
    f.write(preambula2 + "\n\n")
    for i in range(3000):
        f.write(f"def test_circle_counter_orthogonal_shift_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0, 2 * np.pi * radius - eta)}\n')
        f.write(f'    random_shift = {np.random.uniform(-20, 20)}\n')
        f.write(f'    random_width = {np.random.uniform(5, 30)}\n')
        f.write(code3 + "\n\n")
    for i in range(1000):
        f.write(f"def test_circle_counter_orthogonal_shift_with_direct_{i}():\n")
        f.write(f'    random_distance = {np.random.uniform(0.5 * np.pi * radius, 1.5 * np.pi * radius)}\n')
        f.write(f'    random_direct_shift = {np.random.uniform(-0.5 * np.pi * radius, 0.5 * np.pi * radius)}\n    random_shift = {np.random.uniform(-20, 20)}\n    random_width = {np.random.uniform(5, 30)}\n')
        f.write(code4 + "\n\n")
