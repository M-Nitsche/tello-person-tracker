import cv2
from djitellopy import Tello

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
cv2.startWindowThread()


drone = Tello()
drone.connect()

try:
    drone.streamoff()
    drone.streamon()
    frame_read = drone.get_frame_read()

    while True:
        # In reality you want to display frames in a separate thread. Otherwise
        #  they will freeze while the drone moves.
        frame = cv2.resize(frame_read.frame, (640, 480))
        boxes, weights = hog.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), winStride=(8, 8))

        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        for (x, y, w, h) in boxes:
            # display the detected boxes in the colour picture
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("drone", frame)

        key = cv2.waitKey(1) & 0xff
        if key == 27:  # ESC
            break
        elif key == ord('w'):
            drone.move_forward(30)
        elif key == ord('s'):
            drone.move_back(30)
        elif key == ord('a'):
            drone.move_left(30)
        elif key == ord('d'):
            drone.move_right(30)
        elif key == ord('e'):
            drone.rotate_clockwise(30)
        elif key == ord('q'):
            drone.rotate_counter_clockwise(30)
        elif key == ord('r'):
            drone.move_up(30)
        elif key == ord('f'):
            drone.move_down(30)
        elif key == ord('l'):
            drone.land()
        elif key == ord('t'):
            drone.is_flying = True  # Set before the command, so that end() also lands if only the answer got lost
            drone.takeoff()
finally:
    drone.end()  # Lands the drone, also after an error or Ctrl+C
    cv2.destroyAllWindows()
