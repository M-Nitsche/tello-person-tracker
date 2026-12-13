import numpy as np

import cv2 as cv2
from djitellopy import Tello

from threading import Thread


class HOGDrone(Tello):
    FRAME_WIDTH = 960
    FRAME_HEIGHT = 720
    WINDOW_NAME = "HOGDrone"

    def __init__(self, show_stream=False, frame_scale=1.5):
        super().__init__()
        self.frame_scale = frame_scale
        self.connect()
        self.boxes = []
        self.counter = 0

        self.show_stream = show_stream
        self.setup_drone_stream()

        # Histograms of Oriented Gradients for Human Detection (HOG)
        self.detection_running = False
        self.follows_human = False
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.detection_thread = Thread(target=self.detect, daemon=True)

        self.LOGGER.info("Battery of drone {}".format(self.get_battery()))

    def setup_drone_stream(self):
        """Setup the stream of the drone and waits for connection"""
        while not self.stream_on:
            self.LOGGER.info("Setup drone stream ...")
            self.streamoff()  # to terminate previous stream
            self.streamon()
            self.get_frame_read()

        if self.show_stream:
            self.display_stream()

    def start_detection(self):
        """Start HOG detection. The higher the window stride the faster the detection in cost for accuracy.
        Smaller scale values allow for detection of humans in different scales but also increased detection time.
        Scale increases number of bounding boxes and needs following Non-Maximum Suppression.
        """

        self.LOGGER.info('Start human detection')
        self.detection_running = True

        if not self.stream_on:
            self.setup_drone_stream()

        self.detection_thread.start()

    def detect(self, win_stride=(8, 8), padding=(4, 4), scale=1.05):
        while self.detection_running and not self.background_frame_read.stopped:
            frame_resized = cv2.resize(self.background_frame_read.frame, None, fx=self.frame_scale, fy=self.frame_scale)
            frame_resized = cv2.cvtColor(frame_resized, cv2.COLOR_RGB2GRAY)  # Converting frame to greyscale

            boxes, _ = self.hog.detectMultiScale(frame_resized, winStride=win_stride, padding=padding, scale=scale)
            boxes = np.array([[(x, y), (x + w, y + h)] for (x, y, w, h) in boxes])
            self.boxes = self.non_maximum_suppression(boxes)

            if self.follows_human:
                self.translate_detection()

        self.end_detection()

    def end_detection(self):
        self.LOGGER.info('Stop human detection')
        self.detection_thread.stop()
        self.detection_running = False
        self.boxes = []

    @staticmethod
    def rescale_boxes(boxes, scale):
        """Rescales boxes ((xA, yA), (xB, yb)) by the given scaling factors.
        Scaling factors is x-scale (width) and y-scale (height). """
        ow = HOGDrone.FRAME_WIDTH / scale  # original width
        oh = HOGDrone.FRAME_HEIGHT / scale  # … and height
        w = HOGDrone.FRAME_WIDTH
        h = HOGDrone.FRAME_HEIGHT

        M = cv2.getAffineTransform(np.float32([[ow, 0], [ow, oh], [0, oh]]), np.float32([[w, 0], [w, h], [0, h]]))
        return [cv2.transform(box, M) for box in boxes]

    @staticmethod
    def add_boxes(frame, boxes):
        """Adds boxes to given frame. Expects boxes as point coordinates."""
        if len(boxes) == 0:
            return frame

        for ((xA, yA), (xB, yB)) in boxes:
            # display the detected boxes in the colour picture
            cv2.rectangle(frame, (xA, yA), (xB, yB), (255, 0, 0), 1)

        return frame

    # Added in 2026: non_maximum_suppression() stood here, a function from
    # https://pyimagesearch.com/2014/11/17/non-maximum-suppression-object-detection-python/
    # It is left out because of its licence. Later versions use OpenCV instead.

    def follow_human(self):
        self.LOGGER.info('Start following human...')

        if not self.detection_running:
            self.start_detection()

        if not self.is_flying:
            self.takeoff()

        self.follows_human = True

    @staticmethod
    def steering_angle(boxes, frame_width):
        """Returns how many degrees to turn towards the largest box, or 0 if it is already in the middle.
        Positive is clockwise. Expects boxes as point coordinates."""
        (x1, _), (x2, _) = max(boxes, key=lambda box: (box[1][0] - box[0][0]) * (box[1][1] - box[0][1]))
        relative_x = (x1 + x2) / 2 / frame_width
        if 0.45 <= relative_x <= 0.55:
            return 0
        # Suppose camera has 45° width
        return int(45 * (relative_x - 0.5))

    def translate_detection(self):
        """Translates bounding boxes into drone commands."""
        if len(self.boxes) > 0:
            self.counter = 0
            angle = self.steering_angle(self.boxes, HOGDrone.FRAME_WIDTH * self.frame_scale)
            if angle < 0:
                self.rotate_counter_clockwise(-angle)
            elif angle > 0:
                self.rotate_clockwise(angle)
        elif self.counter > 10:
            self.rotate_clockwise(10)
        else:
            self.counter += 1

    def display_stream(self):
        self.LOGGER.info('Display stream')
        cv2.startWindowThread()
        cv2.namedWindow(HOGDrone.WINDOW_NAME)
        if not self.stream_on:
            self.setup_drone_stream()

        self.show_stream = True  # Now the window is setup and detection can display stream

    def end_display_stream(self):
        self.LOGGER.info('Terminating stream window')
        self.show_stream = False
        cv2.destroyWindow(HOGDrone.WINDOW_NAME)

    def end(self):
        self.LOGGER.info('End drone …')
        super().end()
        self.end_detection()
        self.end_display_stream()


if __name__ == '__main__':
    drone = HOGDrone()
    drone.start_detection()

    drone.display_stream()
    while True:
        frame = drone.background_frame_read.frame
        if drone.show_stream:
            # boxes_scaled = self.rescale_boxes(self.boxes, frame_scale)
            #  print(boxes_scaled)
            frame = drone.add_boxes(frame, drone.boxes)
        cv2.imshow(HOGDrone.WINDOW_NAME, frame)
        cv2.waitKey(1)
        key = cv2.waitKey(1) & 0xff
        if key == 27:  # ESC
            drone.end()
            break
        elif key == ord('l'):
            drone.land()
        elif key == ord('t'):
            drone.takeoff()
        elif key == ord('f'):
            drone.follow_human()
    drone.end_display_stream()
