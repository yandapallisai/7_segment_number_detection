from ultralytics import YOLO
import cv2

# ============================================
# LOAD TRAINED MODEL
# ============================================

print("Loading model...")

model = YOLO(

    "best.pt",

    task="detect"
)

print("Model loaded successfully")

# ============================================
# LOAD IMAGE
# ============================================

img = cv2.imread("image.png")

if img is None:

    print("Image not found")

    exit()

# ============================================
# RUN YOLO INFERENCE
# ============================================

results = model(

    img,

    conf=0.5,

    imgsz=640
)

# ============================================
# STORE DETECTIONS
# ============================================

detected = []

# ============================================
# PROCESS RESULTS
# ============================================

for r in results:

    for box in r.boxes:

        # CLASS ID
        cls = int(box.cls[0])

        # LABEL NAME
        label = model.names[cls]

        # IGNORE SCREEN CLASS
        if label == "screen":

            continue

        # CONFIDENCE
        conf = float(box.conf[0])

        # BOUNDING BOX
        x1, y1, x2, y2 = map(

            int,

            box.xyxy[0]
        )

        # CENTER X POSITION
        center_x = (x1 + x2) / 2

        # STORE DETECTION
        detected.append(

            (center_x, label)
        )

        # DRAW RECTANGLE
        cv2.rectangle(

            img,

            (x1, y1),

            (x2, y2),

            (0, 255, 0),

            2
        )

        # DRAW LABEL
        cv2.putText(

            img,

            f"{label} {conf:.2f}",

            (x1, y1 - 10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 255, 0),

            2
        )

        print(

            f"Detected: {label}  Confidence: {conf:.2f}"
        )

# ============================================
# SORT LEFT TO RIGHT
# ============================================

detected.sort(

    key=lambda x: x[0]
)

# ============================================
# REMOVE DUPLICATE DETECTIONS
# ============================================

filtered = []

for item in detected:

    exists = False

    for f in filtered:

        if abs(f[0] - item[0]) < 10:

            exists = True

            break

    if not exists:

        filtered.append(item)

# ============================================
# BUILD FINAL NUMBER
# ============================================

final_number = ""

for item in filtered:

    final_number += str(item[1])

# ============================================
# PRINT FINAL RESULT
# ============================================

print("\n==========================")

print("FINAL DETECTED NUMBER:")

print(final_number)

print("==========================\n")

# ============================================
# SAVE OUTPUT IMAGE
# ============================================

cv2.imwrite(

    "output.png",

    img
)

print("Output image saved as output.png")

# ============================================
# DISPLAY OUTPUT IMAGE
# ============================================

cv2.imshow(

    "Detected Digits",

    img
)

cv2.waitKey(0)

cv2.destroyAllWindows()