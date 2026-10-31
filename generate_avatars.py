import cv2
import numpy as np
from PIL import Image

def create_emotion_avatars(base_path):
    img = cv2.imread(base_path)
    if img is None:
        print("Could not load image")
        return
        
    # Convert to HSV to find the neon green face
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define range for the bright green color in the user's image
    # Green in OpenCV HSV is around H=60
    lower_green = np.array([40, 50, 100])
    upper_green = np.array([90, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Expand the mask slightly to cover the glow
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    # Create a "blank screen" face by filling the masked area with the screen's dark color
    blank_face = img.copy()
    # The dark screen color looks like very dark teal, approx BGR (30, 40, 20) or just black
    blank_face[mask > 0] = [20, 30, 20]
    
    # Add a slight blur to the blanked area to blend it
    blank_face = cv2.GaussianBlur(blank_face, (3,3), 0)
    
    # The face area is roughly in the center-left. Let's find the centroid of the mask.
    M = cv2.moments(mask)
    if M["m00"] != 0:
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
    else:
        cX, cY = 200, 200 # Fallback
        
    print(f"Face center: {cX}, {cY}")
    
    # Helper to draw glowing lines
    def draw_glowing_line(image, pt1, pt2, color=(50, 255, 50), thickness=8, glow_thickness=16):
        # Draw thick glow
        cv2.line(image, pt1, pt2, color, glow_thickness)
        # Blur the glow
        # For a local glow, we just draw with low opacity or draw and then blur, but it's simpler to just draw a thick line and a thin line.
        
    def add_glow(img, elements_img):
        # Blur the elements
        glow = cv2.GaussianBlur(elements_img, (21, 21), 0)
        # Add together
        return cv2.addWeighted(img, 1.0, glow, 1.0, 0)
        
    def draw_eyes(emotion):
        result = blank_face.copy()
        elements = np.zeros_like(result)
        
        y = cY - 20
        lx = cX - 45
        rx = cX + 45
        
        if emotion == "happy":
            # ^ ^
            cv2.line(elements, (lx-20, y+10), (lx, y-10), (50, 255, 100), 8)
            cv2.line(elements, (lx, y-10), (lx+20, y+10), (50, 255, 100), 8)
            
            cv2.line(elements, (rx-20, y+10), (rx, y-10), (50, 255, 100), 8)
            cv2.line(elements, (rx, y-10), (rx+20, y+10), (50, 255, 100), 8)
        elif emotion == "sad":
            # / \ 
            cv2.line(elements, (lx-20, y-10), (lx, y-10), (50, 255, 100), 8)
            cv2.line(elements, (lx, y-10), (lx+15, y+10), (50, 255, 100), 8)
            
            cv2.line(elements, (rx-15, y+10), (rx, y-10), (50, 255, 100), 8)
            cv2.line(elements, (rx, y-10), (rx+20, y-10), (50, 255, 100), 8)
        elif emotion == "angry":
            # \ /
            cv2.line(elements, (lx-20, y-15), (lx+20, y+5), (50, 100, 255), 10) # red-orange angry
            cv2.line(elements, (rx-20, y+5), (rx+20, y-15), (50, 100, 255), 10)
            # eyes
            cv2.circle(elements, (lx, y+15), 10, (50, 100, 255), -1)
            cv2.circle(elements, (rx, y+15), 10, (50, 100, 255), -1)
        elif emotion == "neutral":
            # - -
            cv2.line(elements, (lx-20, y), (lx+20, y), (50, 255, 100), 10)
            cv2.line(elements, (rx-20, y), (rx+20, y), (50, 255, 100), 10)
        elif emotion == "surprised":
            # O O
            cv2.circle(elements, (lx, y), 15, (50, 255, 100), 8)
            cv2.circle(elements, (rx, y), 15, (50, 255, 100), 8)
            
        # Draw original happy smile from user if happy
        if emotion == "happy":
            cv2.ellipse(elements, (cX, cY+20), (30, 15), 0, 0, 180, (50, 255, 100), 8)
        
        # Add glow
        final = add_glow(result, elements)
        # Add sharp core
        final = cv2.addWeighted(final, 1.0, elements, 0.5, 0)
        
        cv2.imwrite(f"assets/avatar_{emotion}.jpg", final)
        print(f"Saved assets/avatar_{emotion}.jpg")

    draw_eyes("happy")
    draw_eyes("sad")
    draw_eyes("angry")
    draw_eyes("neutral")
    draw_eyes("surprised")

create_emotion_avatars("assets/pippo_base.jpg")
