import time

import cv2
import djitellopy
import numpy as np
import pytest

from HOGDrone import HOGDrone

ESC = 27


def box(center_x, width):
    return (center_x - width // 2, 100), (center_x + width // 2, 100 + 2 * width)


def draw_people(*centers):
    """Dark figures on a light 960x720 picture, 420 pixels high."""
    frame = np.full((720, 960, 3), 170, np.uint8)
    for x in centers:
        cv2.circle(frame, (x, 181), 26, (40, 40, 40), -1)
        cv2.ellipse(frame, (x, 281), (49, 84), 0, 0, 360, (40, 40, 40), -1)
        cv2.line(frame, (x - 23, 339), (x - 31, 559), (40, 40, 40), 31)
        cv2.line(frame, (x + 23, 339), (x + 31, 559), (40, 40, 40), 31)
    return frame


class FakeVideo:
    """Stands in for BackgroundFrameRead of djitellopy: a new array for every frame, the old one once frozen."""

    def __init__(self, *people):
        self.picture = draw_people(*people)
        self.frozen = False

    @property
    def frame(self):
        if not self.frozen:
            self.picture = self.picture.copy()
        return self.picture

    def stop(self):
        pass


@pytest.fixture
def drone(monkeypatch):
    """A HOGDrone without a network. Commands end up in drone.sent, and drone.broken makes them fail."""
    sent, broken = [], []

    def send_control_command(self, command, timeout=0):
        sent.append(command)
        if command.split()[0] in broken:
            raise djitellopy.tello.TelloException(command)
        return True

    def get_frame_read(self):
        self.background_frame_read = FakeVideo(760)

    monkeypatch.setattr(djitellopy.tello, 'threads_initialized', True)
    monkeypatch.setattr(djitellopy.Tello, 'connect', lambda self: None)
    monkeypatch.setattr(djitellopy.Tello, 'get_battery', lambda self: 100)
    monkeypatch.setattr(djitellopy.Tello, 'send_control_command', send_control_command)
    monkeypatch.setattr(djitellopy.Tello, 'get_frame_read', get_frame_read)
    for name in ('startWindowThread', 'namedWindow', 'destroyWindow', 'imshow'):
        monkeypatch.setattr(cv2, name, lambda *args: None)

    drone = HOGDrone()
    drone.sent, drone.broken = sent, broken
    sent.clear()
    yield drone
    drone.end()


def fly(drone, monkeypatch, *steps):
    """Runs the main loop. Each step is called once, half a second apart, and returns the key that is pressed."""
    steps = iter(steps)

    def wait_key(delay):
        time.sleep(0.5)
        return next(steps)()

    monkeypatch.setattr(cv2, 'waitKey', wait_key)
    drone.run()


@pytest.mark.parametrize('center_x, angle', [(100, -17), (400, -3), (480, 0), (560, 3), (860, 17)])
@pytest.mark.parametrize('width', [60, 200, 350])
def test_turns_towards_the_person(center_x, angle, width):
    assert HOGDrone.steering_angle([box(center_x, width)], 960) == angle


def test_largest_person_decides():
    assert HOGDrone.steering_angle([box(100, 80), box(860, 200), box(480, 90)], 960) > 0


def test_finds_a_drawn_person(drone):
    [((x1, y1), (x2, y2))] = drone.find_people(draw_people(700))
    assert abs((x1 + x2) / 2 - 700) < 30
    assert y1 < 181 and y2 > 400


def test_finds_nobody_in_an_empty_picture(drone):
    assert drone.find_people(draw_people()) == []


@pytest.mark.parametrize('person, command', [(200, 'ccw'), (760, 'cw')])
def test_picture_to_command(drone, person, command):
    drone.boxes = drone.find_people(draw_people(person))
    drone.translate_detection(960)
    assert [sent.split()[0] for sent in drone.sent] == [command]


def test_looks_around_when_nobody_is_there(drone):
    for _ in range(12):
        drone.translate_detection(960)
    assert drone.sent == ['cw 10']


def test_escape_lands_after_the_last_turn(drone, monkeypatch):
    fly(drone, monkeypatch, lambda: ord('f'), lambda: -1, lambda: ESC)
    assert drone.sent[0] == 'takeoff'
    assert drone.sent[1].startswith('cw')
    assert drone.sent[-2:] == ['land', 'streamoff']
    assert not drone.is_flying


def test_lands_when_the_video_stops(drone, monkeypatch):
    drone.VIDEO_TIMEOUT = 0.1

    def freeze():
        drone.background_frame_read.frozen = True
        return -1

    def check():
        assert drone.sent[-1] == 'land'
        return ESC

    fly(drone, monkeypatch, lambda: ord('f'), freeze, lambda: -1, check)
    assert drone.sent.count('land') == 1


def test_lands_when_a_turn_fails(drone, monkeypatch):
    drone.broken.append('cw')
    fly(drone, monkeypatch, lambda: ord('f'), lambda: -1, lambda: -1, lambda: ESC)
    assert [command.split()[0] for command in drone.sent] == ['takeoff', 'cw', 'land', 'streamoff']


def test_lands_when_the_main_loop_fails(drone, monkeypatch):
    with pytest.raises(ZeroDivisionError):
        fly(drone, monkeypatch, lambda: ord('f'), lambda: 1 / 0)
    assert 'land' in drone.sent and not drone.is_flying


def test_lands_when_the_answer_to_takeoff_is_lost(drone, monkeypatch):
    drone.broken.append('takeoff')
    with pytest.raises(djitellopy.tello.TelloException):
        fly(drone, monkeypatch, lambda: ord('t'))
    assert drone.sent == ['takeoff', 'land', 'streamoff']


def test_can_follow_again_after_landing(drone, monkeypatch):
    fly(drone, monkeypatch, lambda: ord('f'), lambda: ord('l'), lambda: ord('f'), lambda: -1, lambda: ESC)
    commands = [command.split()[0] for command in drone.sent]
    assert commands.count('takeoff') == commands.count('land') == 2
