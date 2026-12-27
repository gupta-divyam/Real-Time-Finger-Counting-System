import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision



options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
    
)

hands = vision.HandLandmarker.create_from_options(options)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

cap = cv2.VideoCapture(0)

def count_fingers(lm, label):
    count = 0

    if label == "Right":
        if lm[4].x < lm[3].x:
            count += 1
            
    else:
        if lm[4].x > lm[3].x:
            count += 1
            

    for tip, joint in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        if lm[tip].y < lm[joint].y:
            count += 1

    return count


while cap.isOpened():
    
    success, frame = cap.read()

    if not success:
        print("Cannot access webcam")
        break

    frame = cv2.flip(frame, 1)
    
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    img = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    results = hands.detect(img)
    total = 0
    h, w = frame.shape[:2]

    for hand, info in zip(
        results.hand_landmarks,
        results.handedness
    ):
        label = info[0].category_name
        total += count_fingers(hand, label)

        points = [
            (int(p.x * w), int(p.y * h))
            for p in hand
        ]


        for a, b in connections:
            
            cv2.line(
                frame, points[a], points[b],
                (255, 255, 255), 2
            )

        for point in points:
            cv2.circle(frame, point, 4, (0, 255, 0), -1)


    cv2.putText(
        frame,
        "Finger Count: " + str(total),
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )
    

    cv2.imshow("Real-Time Finger Counting", frame)


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
