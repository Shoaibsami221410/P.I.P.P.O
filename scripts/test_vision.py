import cv2
import torch
import torchvision.transforms as transforms
import os
import sys
from PIL import Image

# Add the project root to the python path so we can import from ml
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.train_vision import EmotionCNN

def main():
    models_dir = os.path.join("ml", "models")
    model_path = os.path.join(models_dir, "emotion_model.pth")
    cascade_path = os.path.join("data", "haarcascade_frontalface_default.xml")
    
    if not os.path.exists(model_path):
        print("Error: Trained model not found. Run train_vision.py first.")
        return
        
    if not os.path.exists(cascade_path):
        print("Error: Haar cascade XML not found in data/ folder.")
        return

    # Load the checkpoint to get classes and weights
    print("Loading AI Brain...")
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
    classes = checkpoint['classes']
    num_classes = len(classes)
    
    # Initialize the model architecture
    model = EmotionCNN(num_classes)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval() # Set model to evaluation mode (turns off dropout, etc.)
    
    # Define the exact same transformations used during training (minus the random flips)
    transform = transforms.Compose([
        transforms.Resize((100, 100)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Initialize Face Detection
    face_cascade = cv2.CascadeClassifier(cascade_path)
    cap = cv2.VideoCapture(0)
    
    print("Webcam started! Look at the camera to test your AI.")
    print("Press 'q' to quit.")
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        
        for (x, y, w, h) in faces:
            # Add padding
            padding = 20
            ih, iw, _ = frame.shape
            x1, y1 = max(0, x - padding), max(0, y - padding)
            x2, y2 = min(iw, x + w + padding), min(ih, y + h + padding)
            
            if x2 > x1 and y2 > y1:
                # Extract the face crop
                face_crop = frame[y1:y2, x1:x2]
                
                # Convert OpenCV BGR image to PIL RGB Image
                rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_crop)
                
                # Apply transformations and prepare for the model
                input_tensor = transform(pil_img).unsqueeze(0) # Add batch dimension
                
                # Predict!
                with torch.no_grad():
                    outputs = model(input_tensor)
                    # Get the highest probability
                    _, predicted = torch.max(outputs.data, 1)
                    emotion = classes[predicted.item()]
                
                # Draw box and text on the screen
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Emotion: {emotion.upper()}", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                            
        cv2.imshow('NOVA Emotion Tester', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
