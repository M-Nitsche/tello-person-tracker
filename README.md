# Tello Person Tracker

A Python program for the Tello, a small camera drone by Ryze. It looks for people in the live video and turns the drone until the nearest one is in the middle of the picture. The drone turns on the spot and does not fly after anyone.

I wrote it in April 2021.

## How it works

Everything is in [`HOGDrone.py`](HOGDrone.py), which extends the `Tello` class of [djitellopy](https://github.com/damiafuentes/DJITelloPy).

**Finding people.** A thread runs OpenCV's HOG person detector on the newest frame. Where several boxes overlap, non-maximum suppression keeps the best one.

**Turning.** The largest box counts as the nearest person. The further its centre is from the middle of the picture, the more the drone turns. After 11 frames without anyone, it looks around in steps of 10 degrees.

**Landing.** The drone lands when you press ESC, when the program fails, and when there was no new video frame for 3 seconds.

## Running it

Connect the computer to the Wi-Fi of the drone, then:

```bash
pip install -r requirements.txt
python HOGDrone.py
```

| Key | Action |
| --- | --- |
| `t` | Take off |
| `f` | Follow a person, takes off first if needed |
| `l` | Land |
| `ESC` | Land and quit |

[`keyboard_control.py`](keyboard_control.py) is an older script. It shows the detected people too, but you fly the drone yourself: `w` `a` `s` `d` to move, `q` and `e` to turn, `r` and `f` for up and down.

The tests need no drone:

```bash
pip install pytest
pytest
```

## Status

In the 2021 version the steering used the width of the box instead of its centre, so the drone turned left wherever the person was. This and the landing were fixed in 2026. The fixes were tested with drawn figures and a simulated drone, but not on a real one.

The Tello lands by itself after 15 seconds without a command ([SDK guide](https://dl-cdn.ryzerobotics.com/downloads/Tello/Tello%20SDK%202.0%20User%20Guide.pdf)), so it also comes down when a person stays in the middle for that long.

## Credits

The 2021 version used a non-maximum suppression function from [a post by Adrian Rosebrock](https://pyimagesearch.com/2014/11/17/non-maximum-suppression-object-detection-python/) on PyImageSearch. The current version uses the one in OpenCV, and the old function is left out of the history here.

Background reading from back then: [Real-Time Human Detection for Aerial Captured Video Sequences via Deep Models](https://doi.org/10.1155/2018/1639561) (2018).
