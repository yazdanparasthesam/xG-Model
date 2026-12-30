"""Unit tests for the football geometry.

These matter more than they look: distance and angle are the two strongest
features in the model, and an error here would silently degrade every prediction
without any exception being raised.
"""

import math

import pytest

from download_data import point_in_triangle, shot_angle, shot_distance


def test_penalty_spot_distance():
    """The penalty spot is 12 yards from the centre of the goal."""
    assert shot_distance(108.0, 40.0) == pytest.approx(12.0)


def test_goal_line_distance():
    assert shot_distance(120.0, 40.0) == pytest.approx(0.0)


def test_penalty_spot_angle():
    """12 yards out, 8-yard goal mouth -> 2*atan(4/12) radians."""
    assert shot_angle(108.0, 40.0) == pytest.approx(2 * math.atan(4 / 12), rel=1e-9)


def test_angle_is_symmetric_about_the_centre():
    assert shot_angle(100.0, 30.0) == pytest.approx(shot_angle(100.0, 50.0), rel=1e-9)


def test_angle_decreases_with_distance():
    centre = shot_angle(110.0, 40.0)
    edge_of_box = shot_angle(102.0, 40.0)
    halfway = shot_angle(60.0, 40.0)
    assert centre > edge_of_box > halfway > 0


def test_angle_unreachable_position_is_zero():
    """A shot from behind the goal line cannot see the mouth."""
    assert shot_angle(125.0, 40.0) == 0.0


def test_angle_stays_within_valid_range():
    """Floating-point drift must never push acos outside its domain."""
    for x in range(40, 121, 5):
        for y in range(0, 81, 5):
            angle = shot_angle(float(x), float(y))
            assert 0.0 <= angle <= math.pi


def test_point_in_triangle_detects_inside_and_outside():
    shooter = (100.0, 40.0)
    post_top = (120.0, 44.0)
    post_bottom = (120.0, 36.0)

    assert point_in_triangle((110.0, 40.0), shooter, post_top, post_bottom)      # straight ahead
    assert point_in_triangle((118.0, 41.0), shooter, post_top, post_bottom)      # near the mouth
    assert not point_in_triangle((100.0, 60.0), shooter, post_top, post_bottom)  # off to the side
    assert not point_in_triangle((95.0, 40.0), shooter, post_top, post_bottom)   # behind the shooter
