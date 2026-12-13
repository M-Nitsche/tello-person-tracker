from threading import Lock, Thread
import time

import cv2
import numpy as np
from djitellopy import Tello


class HOGDrone(Tello):
    WINDOW_NAME = "HOGDrone"
    VIDEO_TIMEOUT = 3  # seconds without a new frame until the video counts as lost

    def __init__(self, show_stream=False, frame_scale=1.5):
        self.frame_scale = frame_scale
        self.show_stream = show_stream
        self.boxes = []
        self.counter = 0
        self.detection_thread = None
        self.detection_running = False
        self.follows_human = False
        self.command_lock = Lock()

        # Histograms of Oriented Gradients for Human Detection (HOG)
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        super().__init__()
        self.connect()
        self.setup_drone_stream()

        self.LOGGER.info("Battery of drone {}".format(self.get_battery()))

    def send_control_command(self, command, timeout=Tello.RESPONSE_TIMEOUT):
        """The drone does not say which command it answers, so only one thread may wait for an answer at a time."""
        with self.command_lock:
            return super().send_control_command(command, timeout)

    def takeoff(self):
        self.is_flying = True  # Set before the command, so that end() also lands if only the answer got lost
        super().takeoff()

    def land(self):
        self.follows_human = False
        super().land()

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
        if self.detection_running:
            return

        self.LOGGER.info('Start human detection')
        if not self.stream_on:
            self.setup_drone_stream()

        self.detection_running = True
        self.detection_thread = Thread(target=self.detect, daemon=True)
        self.detection_thread.start()

    def detect(self):
        """Runs in its own thread until end_detection is called, the video is lost or something fails."""
        last_frame, last_time = None, time.monotonic()
        try:
            while self.detection_running:
                # When the video stops, djitellopy keeps returning the last frame
                frame = self.background_frame_read.frame
                if frame is last_frame:
                    if time.monotonic() - last_time > self.VIDEO_TIMEOUT:
                        self.LOGGER.error('Lost the video')
                        break
                    time.sleep(0.01)
                    continue

                last_frame, last_time = frame, time.monotonic()
                self.boxes = self.find_people(frame)

                if self.follows_human:
                    self.translate_detection(frame.shape[1])
        except Exception:
            self.LOGGER.exception('Human detection failed')
        finally:
            self.detection_running = False
            self.boxes = []

    def find_people(self, frame, win_stride=(8, 8), padding=(4, 4), scale=1.05, overlap_thresh=0.3):
        """Returns a box ((xA, yA), (xB, yB)) in pixels of the given RGB frame for every person found."""
        frame_resized = cv2.resize(frame, None, fx=self.frame_scale, fy=self.frame_scale)
        frame_resized = cv2.cvtColor(frame_resized, cv2.COLOR_RGB2GRAY)  # Converting frame to greyscale

        boxes, weights = self.hog.detectMultiScale(frame_resized, winStride=win_stride, padding=padding, scale=scale)
        # Non-Maximum Suppression: keeps the best box where several overlap
        picked = cv2.dnn.NMSBoxes(boxes, np.ravel(weights), 0, overlap_thresh)

        boxes = [np.int32(boxes[i] / self.frame_scale).tolist() for i in picked]
        return [((x, y), (x + w, y + h)) for x, y, w, h in boxes]

    def end_detection(self):
        """Stops the detection and waits until its last turn is finished."""
        self.follows_human = False
        self.detection_running = False
        if self.detection_thread is not None:
            self.LOGGER.info('Stop human detection')
            self.detection_thread.join()
            self.detection_thread = None

    @staticmethod
    def add_boxes(frame, boxes):
        """Adds boxes to given frame. Expects boxes as point coordinates."""
        if len(boxes) == 0:
            return frame

        for ((xA, yA), (xB, yB)) in boxes:
            # display the detected boxes in the colour picture
            cv2.rectangle(frame, (xA, yA), (xB, yB), (255, 0, 0), 1)

        return frame

    def follow_human(self):
        self.LOGGER.info('Start following human...')

        self.start_detection()

        if not self.is_flying:
            self.takeoff()

        self.counter = 0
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

    def translate_detection(self, frame_width):
        """Translates bounding boxes into drone commands."""
        if len(self.boxes) > 0:
            self.counter = 0
            angle = self.steering_angle(self.boxes, frame_width)
            if angle < 0:
                self.rotate_counter_clockwise(-angle)
            elif angle > 0:
                self.rotate_clockwise(angle)
        elif self.counter > 10:  # Nobody there for a while, so look around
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
        if self.show_stream:
            self.LOGGER.info('Terminating stream window')
            self.show_stream = False
            cv2.destroyWindow(HOGDrone.WINDOW_NAME)

    def end(self):
        """Lands the drone and cleans up. djitellopy calls this a second time when the object is deleted."""
        self.LOGGER.info('End drone …')
        self.end_detection()
        super().end()
        if self.is_flying:
            self.LOGGER.error('The drone has not confirmed the landing')
        self.end_display_stream()

    def run(self):
        """Shows the video and listens to the keys until ESC is pressed. Always lands at the end."""
        try:
            self.start_detection()
            self.display_stream()

            while True:
                if self.is_flying and not self.detection_running:
                    self.LOGGER.error('Landing because the detection has stopped')
                    self.land()

                # djitellopy delivers RGB, OpenCV shows BGR. This is a copy, so the detector never sees the boxes.
                frame = cv2.cvtColor(self.background_frame_read.frame, cv2.COLOR_RGB2BGR)
                cv2.imshow(HOGDrone.WINDOW_NAME, self.add_boxes(frame, self.boxes))

                key = cv2.waitKey(1) & 0xff
                if key == 27:  # ESC
                    break
                elif key == ord('l'):
                    self.land()
                elif key == ord('t'):
                    self.start_detection()
                    self.takeoff()
                elif key == ord('f'):
                    self.follow_human()
        finally:
            self.end()  # Also after an error or Ctrl+C


if __name__ == '__main__':
    HOGDrone().run()
