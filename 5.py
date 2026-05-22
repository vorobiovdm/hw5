import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

line_points = []
line_ready = False
line_p1, line_p2 = None, None

track_history = {}
crossed_once = {}
count = 0

def mouse_callback(event, x, y, flags, param):
    global line_points, line_ready, line_p1, line_p2

    if event == cv2.EVENT_LBUTTONDOWN and len(line_points) < 2:
        line_points.append((x, y))

        if len(line_points) == 2:
            line_p1, line_p2 = line_points
            line_ready = True


def is_crossing(p1, p2, a, b):
    def sign(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = sign(p1[0], p1[1], p2[0], p2[1], a[0], a[1])
    d2 = sign(p1[0], p1[1], p2[0], p2[1], b[0], b[1])

    return d1 * d2 < 0

def is_valid_motion(prev, curr):
    return np.linalg.norm(np.array(curr) - np.array(prev)) > 5


model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

cap = cv2.VideoCapture("shutterstock_13018979.mov")

cv2.namedWindow("frame")
cv2.setMouseCallback("frame", mouse_callback)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()


    if len(line_points) == 1:
        cv2.circle(display, line_points[0], 5, (0, 0, 255), -1)

    if len(line_points) == 2:
        cv2.line(display, line_points[0], line_points[1], (0, 0, 255), 2)

    if not line_ready:
        cv2.imshow("frame", display)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue


    results = model(frame, verbose=False)[0]

    detections = []
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        # только человек + фильтр качества
        if cls == 0 and conf > 0.5:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

    tracks = tracker.update_tracks(detections, frame=frame)

    # линия
    cv2.line(display, line_p1, line_p2, (0, 0, 255), 2)


    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = track.to_ltrb()

        cx = int((l + r) / 2)
        cy = int((t + b) / 2)

        # история
        if track_id not in track_history:
            track_history[track_id] = []

        track_history[track_id].append((cx, cy))

        # ограничение истории (чтобы не росла бесконечно)
        if len(track_history[track_id]) > 5:
            track_history[track_id].pop(0)

        # состояние crossed
        if track_id not in crossed_once:
            crossed_once[track_id] = False

        # проверка пересечения
        if len(track_history[track_id]) >= 2:

            prev_pt = track_history[track_id][-2]
            curr_pt = track_history[track_id][-1]

            if not crossed_once[track_id]:

                if is_crossing(line_p1, line_p2, prev_pt, curr_pt):

                    if is_valid_motion(prev_pt, curr_pt):
                        crossed_once[track_id] = True
                        count += 1


        cv2.rectangle(display, (int(l), int(t)), (int(r), int(b)), (0, 255, 0), 2)
        cv2.circle(display, (cx, cy), 3, (255, 0, 0), -1)
        cv2.putText(display, f"ID {track_id}", (int(l), int(t) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


    cv2.putText(display, f"Count: {count}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("frame", display)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()