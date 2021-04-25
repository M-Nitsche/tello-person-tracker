import cv2
import numpy as np
from djitellopy import Tello

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
cv2.startWindowThread()


drone = Tello()
drone.connect()
drone.streamoff()
drone.streamon()
frame_read = drone.get_frame_read()

while True:
    # In reality you want to display frames in a seperate thread. Otherwise
    #  they will freeze while the drone moves.
    frame = frame_read.frame
    width = drone.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = drone.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(width)
    print(height)

    frame = cv2.resize(frame, (640, 480))
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    boxes, weights = hog.detectMultiScale(frame, winStride=(8, 8))
    boxes = np.array([[x, y, x + w, y + h] for (x, y, w, h) in boxes])

    #main_box_index = np.argmax([np.abs((xA-xB) * (yA-yB))] for (xA,yA,xB,yB) in boxes)
    #print(f"Main box index is {main_box_index}")
    #main_box = boxes[main_box_index]

    #cv2.rectangle(frame, (main_box[0], main_box[1]), (main_box[2], main_box[3]),(0, 255, 0), 1)

    for (xA, yA, xB, yB) in boxes:
        # display the detected boxes in the colour picture
        cv2.rectangle(frame, (xA, yA), (xB, yB),
                      (0, 255, 0), 2)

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
        drone.takeoff()

cv2.destroyAllWindows()
