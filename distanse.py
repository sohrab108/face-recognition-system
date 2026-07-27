# distanse.py  –  inter-eye distance utility + grid visualisation tool
import math
import cv2


def distance(landmark: list) -> float:
    """
    Compute Euclidean distance between two landmark points.

    landmark : [x1, y1, x2, y2, ...]  — uses first two points
    Returns  : distance in pixels
    """
    x1, y1 = landmark[0], landmark[1]
    x2, y2 = landmark[2], landmark[3]
    d = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    return d


def eye_distance(landmarks: list) -> float:
    """
    Compute inter-eye distance from YuNet landmarks.

    landmarks : 10-element list  [le_x,le_y, re_x,re_y, nose_x,nose_y, lm_x,lm_y, rm_x,rm_y]
    Returns   : pixel distance between left eye and right eye.
    """
    le_x, le_y = landmarks[0], landmarks[1]
    re_x, re_y = landmarks[2], landmarks[3]
    return math.sqrt((re_x - le_x) ** 2 + (re_y - le_y) ** 2)


def draw_grid(image, h_divs: int = 4, w_divs: int = 6):
    """
    Draw a reference grid on an image (in-place).

    h_divs : number of horizontal divisions
    w_divs : number of vertical divisions
    """
    h, w = image.shape[:2]
    step_h = h // h_divs
    step_w = w // w_divs
    color  = (122, 122, 122)
    thick  = 1

    for i in range(1, h_divs):
        y = i * step_h
        cv2.line(image, (0, y), (w, y), color, thick)
    for j in range(1, w_divs):
        x = j * step_w
        cv2.line(image, (x, 0), (x, h), color, thick)

    return image


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot access the webcam")
        exit()

    while True:
        ret, image = cap.read()
        if not ret:
            print("Error: Cannot read a frame from the webcam")
            break

        draw_grid(image)
        cv2.imshow("Webcam Grid", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
