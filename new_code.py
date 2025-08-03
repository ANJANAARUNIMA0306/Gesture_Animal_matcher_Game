import cv2
import mediapipe as mp
import numpy as np
import pygame
import math
import os
import sys
import time

# === Constants ===
PIECE_SIZE = 0.15  # Fraction of frame width
SNAP_THRESHOLD = 0.05 # Fraction of frame width
ANIMAL_NAMES = ["lion", "elephant", "giraffe", "zebra"]
LERP_FACTOR = 0.2  # Smoothing factor for dragging
FRAME_WIDTH = 1560  # Reduced frame width
FRAME_HEIGHT = 850 # Reduced frame height

# === Initialize pygame ===
pygame.init()
pygame.mixer.init()

# === Sound Loading ===
success_sound = None
background_music = None
try:
    if os.path.exists("success.wav"):
        success_sound = pygame.mixer.Sound("success.wav")
    else:
        print("⚠️ 'success.wav' not found. Success sound disabled.")
    if os.path.exists("background_music.mp3"):
        pygame.mixer.music.load("background_music.mp3")
        pygame.mixer.music.play(-1)  # Loop indefinitely
    else:
        print("⚠️ 'background_music.mp3' not found. Music disabled.")
except Exception as e:
    print("⚠️ Could not load audio:", e)

# === Placeholder Image Generator ===
def create_placeholder_image(size, name):
    img = np.zeros((size, size, 4), dtype=np.uint8)
    img[:, :, 3] = 255  # Full opacity
    img[:, :, 0] = 200  # Light gray background
    cv2.putText(img, name[0].upper(), (size//4, size//2), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255, 255), 2)
    return img

# === Load Animal Pieces ===
def load_pieces(frame_w, frame_h):
    pieces = []
    piece_size = int(frame_w * PIECE_SIZE)
    for i, name in enumerate(ANIMAL_NAMES):
        try:
            path = f"animal_{name}.png"
            if not os.path.exists(path):
                print(f"⚠️ {path} not found. Using placeholder.")
                img = create_placeholder_image(piece_size, name)
            else:
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is None or img.shape[2] < 4:
                    print(f"⚠️ {path} invalid. Using placeholder.")
                    img = create_placeholder_image(piece_size, name)
                else:
                    img = cv2.resize(img, (piece_size, piece_size))
            pieces.append({
                "name": name,
                "image": img,
                "pos": [int(frame_w * 0.2 + i * frame_w * 0.2), int(frame_h * 0.5)],
                "target": [int(frame_w * (0.1 + i * 0.2)), int(frame_h * 0.2)],
                "placed": False,
                "dragging": False
            })
        except Exception as e:
            print(f"⚠️ Failed to load animal {name}: {e}. Using placeholder.")
            img = create_placeholder_image(piece_size, name)
            pieces.append({
                "name": name,
                "image": img,
                "pos": [int(frame_w * 0.2 + i * frame_w * 0.2), int(frame_h * 0.5)],
                "target": [int(frame_w * (0.1 + i * 0.2)), int(frame_h * 0.2)],
                "placed": False,
                "dragging": False
            })
    return pieces, piece_size

# === MediaPipe Hands Setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# === Webcam Setup ===
def find_working_camera(max_index=10):
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_ANY)
        if cap.isOpened():
            cap.release()
            return i
    return None

cam_index = None
while cam_index is None:
    cam_index = find_working_camera()
    if cam_index is None:
        print("❌ No webcam found. Connect a webcam and try again.")
        retry = input("Try again? (y/n): ").lower()
        if retry != 'y':
            print("👋 Exiting.")
            sys.exit()

cap = cv2.VideoCapture(cam_index)
print(f"✅ Webcam {cam_index} accessed successfully.")
print("🎮 Gesture Animal Matcher started! Pinch to drag animals to their targets. Make a fist to reset after winning.")

# === Helper Functions ===
def distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def inside_piece(x, y, piece, piece_size):
    px, py = piece["pos"]
    return px < x < px + piece_size and py < y < py + piece_size

def overlay_image(bg, overlay, pos):
    x, y = map(int, pos)
    h, w = overlay.shape[:2]
    if y + h > bg.shape[0] or x + w > bg.shape[1] or x < 0 or y < 0:
        return
    alpha = overlay[:, :, 3] / 255.0
    for c in range(3):
        bg[y:y+h, x:x+w, c] = bg[y:y+h, x:x+w, c] * (1 - alpha) + overlay[:, :, c] * alpha

def lerp(start, end, factor):
    return start + (end - start) * factor

# === Reset Game ===
def reset_game(pieces, frame_w, frame_h):
    for i, piece in enumerate(pieces):
        piece["pos"] = [int(frame_w * 0.2 + i * frame_w * 0.2), int(frame_h * 0.5)]
        piece["placed"] = False
        piece["dragging"] = False

# === Main Game Loop ===
cv2.namedWindow('Gesture Animal Matcher', cv2.WND_PROP_AUTOSIZE)

ret, frame = cap.read()
if not ret:
    print("❌ Cannot access webcam.")
    cap.release()
    sys.exit()

# Resize frame to reduced size
frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
h, w, _ = frame.shape
pieces, piece_size = load_pieces(w, h)
snap_threshold = w * SNAP_THRESHOLD

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame not received from webcam.")
        break

    # Resize frame
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    pinch = False
    pinch_point = None
    fist = False

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            thumb_tip = int(lm[4].x * w), int(lm[4].y * h)
            index_tip = int(lm[8].x * w), int(lm[8].y * h)
            middle_tip = int(lm[12].x * w), int(lm[12].y * h)
            ring_tip = int(lm[16].x * w), int(lm[16].y * h)
            pinky_tip = int(lm[20].x * w), int(lm[20].y * h)
            wrist = int(lm[0].x * w), int(lm[0].y * h)

            # Dynamic pinch threshold
            hand_size = distance(wrist, middle_tip)
            pinch_threshold = hand_size * 0.2
            d1 = distance(thumb_tip, index_tip)
            d2 = distance(thumb_tip, middle_tip)
            if d1 < pinch_threshold and d2 < pinch_threshold:
                pinch = True
                pinch_point = ((index_tip[0] + middle_tip[0]) // 2,
                              (index_tip[1] + middle_tip[1]) // 2)

            # Fist detection for reset
            d3 = distance(thumb_tip, ring_tip)
            d4 = distance(thumb_tip, pinky_tip)
            if d1 < pinch_threshold and d2 < pinch_threshold and d3 < pinch_threshold and d4 < pinch_threshold:
                fist = True

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Handle dragging
    for piece in pieces:
        if piece["placed"]:
            continue
        if pinch and pinch_point:
            if inside_piece(pinch_point[0], pinch_point[1], piece, piece_size) or piece["dragging"]:
                target_x = pinch_point[0] - piece_size // 2
                target_y = pinch_point[1] - piece_size // 2
                piece["pos"][0] = lerp(piece["pos"][0], target_x, LERP_FACTOR)
                piece["pos"][1] = lerp(piece["pos"][1], target_y, LERP_FACTOR)
                piece["dragging"] = True
        elif piece["dragging"]:
            dx = piece["pos"][0] - piece["target"][0]
            dy = piece["pos"][1] - piece["target"][1]
            if abs(dx) < snap_threshold and abs(dy) < snap_threshold:
                piece["pos"] = list(piece["target"])
                piece["placed"] = True
                if success_sound:
                    success_sound.play()
            piece["dragging"] = False

    # Draw game title
    cv2.putText(frame, "Gesture Animal Matcher", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)  # Black outline
    cv2.putText(frame, "Gesture Animal Matcher", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)  # White text

    # Draw targets with semi-transparent background
    for i, piece in enumerate(pieces):
        x, y = map(int, piece["target"])
        color = (0, 255, 0) if piece["placed"] else (0, 255, 255)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + piece_size, y + piece_size), color, -1)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        cv2.rectangle(frame, (x, y), (x + piece_size, y + piece_size), color, 3)
        cv2.putText(frame, piece["name"].capitalize(), (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Overlay pieces with dragging highlight
    for piece in pieces:
        pos = piece["pos"]
        overlay_image(frame, piece["image"], pos)
        if piece["dragging"]:
            x, y = map(int, pos)
            cv2.rectangle(frame, (x, y), (x + piece_size, y + piece_size), (0, 0, 255), 2)

    # Win condition and reset
    if all(p["placed"] for p in pieces):
        cv2.putText(frame, "All Animals Matched! Make a fist to reset.", (200,500),
                    cv2.FONT_HERSHEY_SIMPLEX,1, (255, 255, 0), 2)
        if fist:
            reset_game(pieces, w, h)

    # Display frame
    cv2.imshow("Gesture Animal Matcher", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# === Cleanup ===
cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()
print("👋 Game exited.")