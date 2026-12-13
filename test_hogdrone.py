import pytest

from HOGDrone import HOGDrone


def box(center_x, width):
    return (center_x - width // 2, 100), (center_x + width // 2, 100 + 2 * width)


@pytest.mark.parametrize('center_x, angle', [(100, -17), (400, -3), (480, 0), (560, 3), (860, 17)])
@pytest.mark.parametrize('width', [60, 200, 350])
def test_turns_towards_the_person(center_x, angle, width):
    assert HOGDrone.steering_angle([box(center_x, width)], 960) == angle


def test_largest_person_decides():
    assert HOGDrone.steering_angle([box(100, 80), box(860, 200), box(480, 90)], 960) > 0
