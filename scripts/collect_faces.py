import cv2
import os
import time

def main():
    # Setup directories
    output_dir = os.path.join("data", "raw", "user_faces")
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize OpenCV Face Detection (Haar Cascade)
    cascade_path = os.path.join("data", "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # Open Webcam (0 is usually the default laptop webcam)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    print(f"Webcam opened successfully. Saving images to {output_dir}")
    print("INSTRUCTIONS:")
    print(" - Press 's' to save the current cropped face to the dataset.")
    print(" - Press 'q' to quit.")
    
    img_count = 0
    
    while True:
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            break
            
        # Flip the frame horizontally for a selfie-view display
        frame = cv2.flip(frame, 1)
        
        # Convert the BGR image to Grayscale (required for Haar cascades)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Process the image and find faces
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        
        display_frame = frame.copy()
        face_crop = None
        
        for (x, y, w, h) in faces:
            # Draw the bounding box on the display frame
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Add some padding to the crop (optional but recommended for better training later)
            padding = 20
            ih, iw, _ = frame.shape
            x1, y1 = max(0, x - padding), max(0, y - padding)
            x2, y2 = min(iw, x + w + padding), min(ih, y + h + padding)
            
            # Get the cropped face
            if x2 > x1 and y2 > y1:
                face_crop = frame[y1:y2, x1:x2]
                break # Just take the first face detected
        
        # Display instructions on screen
        cv2.putText(display_frame, "Press 's' to Save Face | Press 'q' to Quit", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Saved: {img_count}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
        # Show the video feed
        cv2.imshow('NOVA Dataset Collector', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s') and face_crop is not None:
            # Save the cropped face
            timestamp = int(time.time() * 1000)
            filename = os.path.join(output_dir, f"face_{timestamp}.jpg")
            cv2.imwrite(filename, face_crop)
            print(f"Saved {filename}")
            img_count += 1
            
            # Flash effect on the screen to indicate capture
            flash = display_frame.copy()
            flash[:] = (255, 255, 255)
            cv2.imshow('NOVA Dataset Collector', flash)
            cv2.waitKey(100)
            
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
