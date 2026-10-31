import cv2
import torch
import os
import sys
from facenet_pytorch import MTCNN, InceptionResnetV1

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def register_face():
    print("\n--- NOVA Biometric Face Registration ---")
    name = input("Enter your full name: ").strip()
    if not name:
        print("Name cannot be empty. Exiting.")
        return
        
    models_dir = os.path.join("ml", "models")
    os.makedirs(models_dir, exist_ok=True)
    known_faces_path = os.path.join(models_dir, "known_faces.pt")
    
    device = torch.device('cpu')
    print("Initializing Biometric Scanners (Downloading models if first time)...")
    mtcnn = MTCNN(keep_all=False, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    
    print("\nStarting webcam...")
    print("INSTRUCTIONS:")
    print("1. Look directly at the camera.")
    print("2. Press 'SPACE' to capture your face.")
    print("3. We need 5 captures from slightly different angles.")
    
    cap = cv2.VideoCapture(0)
    embeddings = []
    
    while len(embeddings) < 5:
        success, frame = cap.read()
        if not success:
            break
            
        # Draw instructions
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Captures: {len(embeddings)}/5", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, "Press SPACE to capture", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow("Biometric Registration", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 32: # Spacebar
            # Convert frame to RGB for MTCNN
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect face and get cropped tensor
            face_tensor = mtcnn(rgb_frame)
            if face_tensor is not None:
                # Calculate embedding
                face_tensor = face_tensor.unsqueeze(0).to(device)
                with torch.no_grad():
                    emb = resnet(face_tensor)
                embeddings.append(emb)
                print(f"Captured {len(embeddings)}/5")
                # Flash the screen
                cv2.rectangle(display_frame, (0,0), (frame.shape[1], frame.shape[0]), (255, 255, 255), -1)
                cv2.imshow("Biometric Registration", display_frame)
                cv2.waitKey(100)
            else:
                print("No face detected. Ensure you are well lit and facing the camera.")
                
        elif key == 27 or key == ord('q'): # ESC or q
            print("Cancelled.")
            cap.release()
            cv2.destroyAllWindows()
            return
            
    cap.release()
    cv2.destroyAllWindows()
    
    print("\nCalculating master biometric signature...")
    # Average the 5 embeddings to create a highly accurate master signature
    stacked_embeddings = torch.cat(embeddings, dim=0)
    master_embedding = torch.mean(stacked_embeddings, dim=0)
    
    # Load existing faces dictionary if it exists
    known_faces = {}
    if os.path.exists(known_faces_path):
        known_faces = torch.load(known_faces_path)
        
    known_faces[name] = master_embedding
    
    torch.save(known_faces, known_faces_path)
    print(f"\nSUCCESS! {name}'s biometric signature has been saved to {known_faces_path}")
    print("Pippo will now recognize you when you sit at the computer.")

if __name__ == "__main__":
    register_face()
