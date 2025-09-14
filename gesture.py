import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Function to classify gesture based on landmarks
def classify_gesture(landmarks):
    # Convert landmarks to numpy array
    coords = np.array([(lm.x, lm.y) for lm in landmarks.landmark])

    # Finger tip landmarks (index: [thumb, index, middle, ring, pinky])
    tips = [4, 8, 12, 16, 20]
    # PIP joints (below tips) to compare with
    pips = [3, 6, 10, 14, 18]

    fingers = []
    for tip, pip in zip(tips[1:], pips[1:]):  # skip thumb for now
        fingers.append(coords[tip, 1] < coords[pip, 1])  # True if finger extended

    # Thumb check (compare x position instead of y)
    if coords[4, 0] < coords[3, 0]:  # thumb pointing left (for right hand)
        thumb = True
    else:
        thumb = False

    # Rules for gestures
    if all(fingers) and thumb:      # All extended
        return "Open Palm 🖐️"
    elif not any(fingers) and not thumb:  # All curled
        return "Fist ✊"
    elif not any(fingers) and thumb:      # Only thumb extended
        return "Thumbs Up 👍"
    else:
        return "Unknown ❓"

# Open webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Classify gesture
            gesture = classify_gesture(hand_landmarks)

            # Display gesture label
            cv2.putText(frame, gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()





