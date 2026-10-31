import cv2
import torch
import torchvision.transforms as transforms
import os
import sys
import threading
import time
from PIL import Image
from collections import deque
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torchvision import models
from facenet_pytorch import InceptionResnetV1

class EmotionRecognizer:
    def __init__(self):
        models_dir = os.path.join("ml", "models")
        model_path = os.path.join(models_dir, "emotion_model.pth")
        cascade_path = os.path.join("data", "haarcascade_frontalface_default.xml")
        known_faces_path = os.path.join(models_dir, "known_faces.pt")
        
        self.is_ready = False
        self.latest_frame = None
        self.latest_emotion = None
        self.latest_identity = None
        self.emotion_history = deque(maxlen=5) # Temporal smoothing window
        
        if not os.path.exists(model_path) or not os.path.exists(cascade_path):
            print("[Warning] Vision model or cascade XML not found. Vision disabled.")
            return

        # Load Emotion Model
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
        self.classes = checkpoint['classes']
        num_classes = len(self.classes)
        
        import torch.nn as nn
        self.model = models.mobilenet_v2()
        self.model.classifier[1] = nn.Linear(self.model.last_channel, num_classes)
        
        try:
            self.model.load_state_dict(checkpoint['state_dict'])
            self.model.eval()
        except RuntimeError as e:
            print(f"[Warning] Failed to load vision model weights. Vision disabled. Error: {e}")
            return
            
        self.emotion_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Load Identity Model
        self.known_faces = {}
        self.identity_model = None
        if os.path.exists(known_faces_path):
            self.known_faces = torch.load(known_faces_path, map_location='cpu')
            self.identity_model = InceptionResnetV1(pretrained='vggface2').eval()
            
            self.identity_transform = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            print(f"[Vision] Loaded {len(self.known_faces)} biometric identities.")
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.is_ready = True
        
        self.current_cam_index = 0
        # Use DirectShow on Windows for better stability
        self.cap = cv2.VideoCapture(self.current_cam_index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(self.current_cam_index)
            
        if self.cap and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.running = True
        self.thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.thread.start()
        
    def _camera_loop(self):
        frame_counter = 0
        fail_count = 0
        max_cameras = 3
        while self.running:
            if not self.cap or not self.cap.isOpened():
                time.sleep(2)
                self.cap = cv2.VideoCapture(self.current_cam_index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(self.current_cam_index)
                if not self.cap.isOpened():
                    self.current_cam_index = (self.current_cam_index + 1) % max_cameras
                continue
                
            success, frame = self.cap.read()
            if success:
                fail_count = 0
                self.latest_frame = frame
                
                # Only run the heavy AI on every 10th frame (~3 FPS)
                if frame_counter % 10 == 0:
                    self._process_frame_ai(frame)
                    
                frame_counter += 1
            else:
                fail_count += 1
                time.sleep(0.5) # Prevent CPU spinning and log spam
                if fail_count > 10:
                    print(f"[Vision] Camera {self.current_cam_index} driver froze. Hunting for another camera...")
                    self.cap.release()
                    self.cap = None
                    self.current_cam_index = (self.current_cam_index + 1) % max_cameras
                    fail_count = 0
            
            time.sleep(0.03) # ~30 FPS for the video feed
            
    def _process_frame_ai(self, frame):
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = gray_frame.mean()
        
        # Stricter face detection to avoid false positives (like pillows)
        faces = self.face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=8, minSize=(100, 100))
        
        emotion = None
        emotion_conf = 0.0
        identity = "Unknown Person"
        
        # Sort faces by area (width * height) so we always target the primary user (the largest face)
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        
        for (x, y, w, h) in faces:
            padding = 20
            ih, iw, _ = frame.shape
            x1, y1 = max(0, x - padding), max(0, y - padding)
            x2, y2 = min(iw, x + w + padding), min(ih, y + h + padding)
            
            if x2 > x1 and y2 > y1:
                face_crop = frame[y1:y2, x1:x2]
                rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_crop)
                
                # 1. Detect Emotion
                emo_tensor = self.emotion_transform(pil_img).unsqueeze(0)
                with torch.no_grad():
                    outputs = self.model(emo_tensor)
                    probs = torch.softmax(outputs.data, dim=1)
                    confidence, predicted = torch.max(probs, 1)
                    emotion = self.classes[predicted.item()]
                    emotion_conf = confidence.item()
                
                # 2. Detect Identity
                if self.identity_model and self.known_faces:
                    id_tensor = self.identity_transform(pil_img).unsqueeze(0)
                    with torch.no_grad():
                        emb = self.identity_model(id_tensor)
                        best_match = None
                        best_sim = -1.0
                        
                        for name, known_emb in self.known_faces.items():
                            sim = F.cosine_similarity(emb, known_emb.unsqueeze(0)).item()
                            if sim > best_sim:
                                best_sim = sim
                                best_match = name
                        
                        if best_sim > 0.6:
                            identity = best_match
                
                self.latest_face_rect = (x, y, w, h)
                break 
                
        # Only update cache if we found a face, or if it's been empty for a few frames
        # Actually, let's strictly update the cache to whatever this frame saw.
        # But Haar cascades flicker. Let's use a simple smoothing mechanism.
        if emotion:
            if emotion_conf < 0.50:
                emotion = "UNKNOWN"
                
            # If a new person sits down (or Identity swaps), instantly clear the old person's history
            if identity != getattr(self, 'latest_identity', None) and getattr(self, 'latest_identity', None) is not None:
                self.emotion_history.clear()
                
            # Confidence-weighted Temporal Smoothing
            self.emotion_history.append((emotion, emotion_conf))
            
            score_map = {}
            for e, c in self.emotion_history:
                score_map[e] = score_map.get(e, 0.0) + c
                
            candidate_emotion = max(score_map.items(), key=lambda x: x[1])[0]
            candidate_score = score_map[candidate_emotion]
            
            # Hysteresis (State Inertia)
            if getattr(self, 'latest_emotion', None) in [None, "UNKNOWN"]:
                self.latest_emotion = candidate_emotion
            elif candidate_emotion != self.latest_emotion:
                current_score = score_map.get(self.latest_emotion, 0.0)
                # Switch Threshold: The new emotion must have strong absolute evidence (>2.0 out of 5.0)
                # AND it must beat the current emotion's score by a significant margin (1.5x)
                if candidate_score > 2.0 and candidate_score > (current_score * 1.5):
                    self.latest_emotion = candidate_emotion
            
            # Save the true confidence of the currently locked emotion
            locked_score = score_map.get(self.latest_emotion, 0.0)
            self.latest_confidence = (locked_score / max(1, len(self.emotion_history))) * 100.0

            self.latest_identity = identity
            self.vision_state = "OK"
            self.empty_frames = 0
        else:
            self.empty_frames = getattr(self, 'empty_frames', 0) + 1
            # Only declare the room empty if 3 consecutive AI frames (1 second) had no face
            if self.empty_frames > 3:
                self.emotion_history.clear()
                self.latest_emotion = None
                self.latest_identity = None
                self.latest_confidence = 0.0
                if avg_brightness < 15:
                    self.vision_state = "BLIND"
                else:
                    self.vision_state = "EMPTY_ROOM"

    def get_latest_frame(self):
        return self.latest_frame
        
    def get_current_emotion(self, num_frames=1):
        if not self.is_ready or self.latest_frame is None:
            return None, None, "ERROR", 0.0
            
        state = getattr(self, 'vision_state', "EMPTY_ROOM")
        conf = getattr(self, 'latest_confidence', 0.0)
        return self.latest_emotion, self.latest_identity, state, conf
        
    def stop(self):
        self.running = False
        if hasattr(self, 'cap') and self.cap and self.cap.isOpened():
            self.cap.release()
