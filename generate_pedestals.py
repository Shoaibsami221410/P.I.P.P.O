import cv2
import numpy as np
import glob

def add_pedestal(img_path):
    img = cv2.imread(img_path)
    if img is None: return
    
    h, w = img.shape[:2]
    cx, cy = w//2, h - 30 # Bottom center
    
    # Draw glowing cyan rings (pedestal)
    overlay = img.copy()
    cv2.ellipse(overlay, (cx, cy), (120, 25), 0, 0, 360, (255, 255, 255), 2)
    cv2.ellipse(overlay, (cx, cy), (130, 30), 0, 0, 360, (255, 200, 100), 4) # Cyan glow
    cv2.ellipse(overlay, (cx, cy), (140, 35), 0, 0, 360, (255, 100, 50), 1)
    
    # Add vertical holographic beams
    cv2.line(overlay, (cx - 120, cy), (cx - 120, cy - 100), (255, 200, 100), 2)
    cv2.line(overlay, (cx + 120, cy), (cx + 120, cy - 100), (255, 200, 100), 2)
    
    # Blend
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    cv2.imwrite(img_path, img)
    print(f"Added pedestal to {img_path}")

for path in glob.glob("assets/avatar_*.jpg"):
    add_pedestal(path)
