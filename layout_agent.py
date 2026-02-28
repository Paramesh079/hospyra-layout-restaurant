import cv2
import numpy as np
from ultralytics import YOLO

# -----------------------------
# Load YOLO model
# -----------------------------
model = YOLO("yolov8n.pt")  # Replace with your trained table model

# -----------------------------
# Open Video
# -----------------------------
cap = cv2.VideoCapture("/home/paramesh/Downloads/layout_restaurant/output_trimmed.mp4")

ret, prev_frame = cap.read()
if not ret:
    raise Exception("Could not read video")

prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

# ORB for feature detection
orb = cv2.ORB_create(2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# Global accumulated transform
T_total = np.eye(3)

# Create a resizable window and set its size to fit most screens
cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Frame", 1280, 720)

# Create a map canvas and a resizable window for the layout map
layout_map = np.full((10000, 10000, 3), 40, dtype=np.uint8) # Dark gray background
# Draw subtle grid lines to look like a floor plan
for i in range(0, 10000, 200):
    cv2.line(layout_map, (i, 0), (i, 10000), (60, 60, 60), 2)
    cv2.line(layout_map, (0, i), (10000, i), (60, 60, 60), 2)

offset_x, offset_y = 5000, 5000
cv2.namedWindow("Layout Map", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Layout Map", 800, 800)

tracked_tables = set()
mapped_positions = {}   # track_id -> (map_x, map_y)
table_id_map = {}
next_table_id = 1

frame_index = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # -----------------------------------------
    # 1️⃣ Estimate camera motion (pixel space)
    # -----------------------------------------
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(gray, None)

    if des1 is not None and des2 is not None:
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)

        if len(pts1) > 10:
            M, mask = cv2.estimateAffinePartial2D(pts1, pts2)

            if M is not None:
                # Convert 2x3 affine to 3x3 matrix
                M_3x3 = np.vstack([M, [0,0,1]])

                # Accumulate transform
                T_total = T_total @ M_3x3

    # -----------------------------------------
    # 2️⃣ Detect tables using YOLO tracking
    # -----------------------------------------
    results = model.track(frame, persist=True, verbose=False)

    current_tables = []

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            track_id = int(box.id[0]) if box.id is not None else -1

            # Class ID 60 is 'dining table' in COCO dataset
            if cls_id == 60 and confidence > 0.5 and track_id != -1:
                if track_id not in table_id_map:
                    table_id_map[track_id] = next_table_id
                    next_table_id += 1
                display_id = table_id_map[track_id]

                x1, y1, x2, y2 = box.xyxy[0]
                cx = float((x1 + x2) / 2)
                cy = float((y1 + y2) / 2)

                current_tables.append({
                    'track_id': track_id,
                    'display_id': display_id,
                    'cx': cx, 'cy': cy,
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
                })

    # -----------------------------------------
    # 3️⃣ Map tables to global floor plan using ORB Transform
    # -----------------------------------------
    if current_tables:
        T_inv = np.linalg.inv(T_total)

        for t in current_tables:
            t_id = t['track_id']
            display_id = t['display_id']

            # Calculate its position using the global affine frame 0 transform
            if t_id not in mapped_positions:
                point = np.array([t['cx'], t['cy'], 1]).reshape(3,1)
                ref_point = T_inv @ point
                ref_x = float(ref_point[0, 0])
                ref_y = float(ref_point[1, 0])
                
                mapped_positions[t_id] = (int(ref_x + offset_x), int(ref_y + offset_y))

            map_x, map_y = mapped_positions[t_id]

            # Draw a point on the layout map only once per tracked table
            if t_id not in tracked_tables:
                tracked_tables.add(t_id)
                print(f"Frame {frame_index} | Plotting Table {display_id}")
                if 0 <= map_x < layout_map.shape[1] and 0 <= map_y < layout_map.shape[0]:
                    # Glow effect (BGR format) - INCREASED SIZES
                    cv2.circle(layout_map, (map_x, map_y), 110, (50, 100, 150), -1)  # faint glow
                    cv2.circle(layout_map, (map_x, map_y), 90, (50, 140, 200), -1)  # stronger glow
                    
                    # Main Outer Gold/Orange Border
                    cv2.circle(layout_map, (map_x, map_y), 75, (35, 137, 219), -1)
                    # Inner lighter orange body
                    cv2.circle(layout_map, (map_x, map_y), 65, (60, 160, 255), -1)
                    
                    # Text T1, T2 centered
                    text = f"T{display_id}"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 2.0
                    thickness = 5
                    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                    text_x = map_x - text_size[0] // 2
                    text_y = map_y + text_size[1] // 2
                    cv2.putText(layout_map, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)

            # Draw rectangle and point in the video frame
            cv2.rectangle(frame, (int(t['x1']), int(t['y1'])), (int(t['x2']), int(t['y2'])), (0, 255, 0), 2)
            cv2.circle(frame, (int(t['cx']), int(t['cy'])), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"T{display_id}", (int(t['x1']), int(t['y1']) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    prev_gray = gray
    frame_index += 1

    cv2.imshow("Frame", frame)
    cv2.imshow("Layout Map", layout_map)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
print("Saving layout map to restaurant_layout_map.png...")
cv2.imwrite("restaurant_layout_map.png", layout_map)
cv2.destroyAllWindows()