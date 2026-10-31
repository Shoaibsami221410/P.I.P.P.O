# NOVA AI PET (P.I.P.P.O.)
**Personal Intelligent Predictive & Proactive Operator**

NOVA AI PET (affectionately named P.I.P.P.O.) is a highly advanced, self-aware desktop AI companion. Built with an immersive, movie-quality "J.A.R.V.I.S-style" Cyan HUD, Pippo seamlessly blends deep learning computer vision, native Bengali/English voice synthesis, and massive Large Language Models (LLMs) to create a truly sentient feeling digital assistant.

## 🌟 Key Features

### 1. The Core UI (J.A.R.V.I.S Cyan HUD)
- **Built in CustomTkinter:** A purely native Python implementation of a high-end Sci-Fi interface.
- **Audio-Reactive Canvas Engine:** The central core generates 120 geometric equalizer bars using Sine wave mathematics that physically react in real-time when the AI is speaking.
- **Dynamic State Transitions:** The core expands and reveals the "P.I.P.P.O." entity when processing, and collapses to an idle orb when silent.
- **Live EKG Monitor:** A continuous, animated heartbeat monitor rendered via Canvas.

### 2. Biometric Vision Engine
- **Auto-Hunting Camera Logic:** Automatically scans hardware ports to bypass broken/virtual cameras and lock onto the physical laptop webcam (Index 0).
- **Deep Learning Recognition:** Uses `facenet_pytorch` (InceptionResnetV1) and MobileNetV2 to detect the user's identity and current emotional state.
- **Security Awareness:** If an unknown stranger is detected, Pippo's personality engine overrides his tasks, yells at the intruder, and triggers a `lock_workstation` tool.

### 3. The "Brain" (LLaMA-3 70B via Groq)
- **Massive Intelligence:** Powered by Meta's flagship `llama3-70b-8192` model.
- **LPU Acceleration:** Hosted on Groq for near-instantaneous inference and conversational speed.
- **Strict Obedience & Emotional Engine:** Pippo has a volatile internal mood (Happy, Sad, Angry) that influences his text, but is bound by a strict obedience rule to always execute user commands (like playing YouTube videos) regardless of his current mood.

### 4. Cultural & Religious Context Awareness
- **Native Banglish Support:** Uses Google Speech-to-Text (`bn-BD`) and Edge-TTS (`bn-BD-NabanitaNeural`) to flawlessly understand and speak native Bengali and Banglish.
- **Hanafi Prayer Tracking:** Integrates with the Aladhan API (School=1) to track strict Hanafi prayer times in Bangladesh (Dhaka). Pippo will actively remind the user to pray if a Salah time is approaching.

---

## 🛠️ System Architecture

```mermaid
graph TD
    A[Camera Feed] --> B(Vision Engine: recognizer.py)
    B -->|Identity, Emotion, Status| C{Context Aggregator}
    
    D[Microphone Feed] --> E(Listener: listener.py)
    E -->|Transcribed Banglish/English| C
    
    F[System Stats] -->|Battery, CPU, Window| C
    G[Aladhan API] -->|Prayer Times| C
    
    C -->|Constructed System Prompt| H[Groq API: LLaMA-3 70B]
    
    H -->|Tool Calls| I[Tools: YouTube, Lock Screen]
    H -->|Text & Mood| J[Desktop UI: desktop.py]
    
    J -->|Text String| K[Edge TTS: speaker.py]
    K -->|Audio Output| L[Speaker]
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- Python 3.10+
- A working Webcam
- API Keys for Groq (OpenAI compatible) and OpenWeather

### 2. Environment Configuration
Create a `.env` file in the root directory:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=gsk_your_groq_api_key_here
DATABASE_URL=sqlite:///./nova_ai.db
DEBUG=True
LOG_LEVEL=INFO
ENVIRONMENT=development
```

### 3. Virtual Environment & Dependencies
```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install requirements (PyTorch, OpenCV, CustomTkinter, Edge-TTS, etc.)
pip install -r requirements.txt
```

### 4. Launching P.I.P.P.O.
To launch the full Graphical User Interface (HUD), run:
```powershell
python main.py --gui
```
*(Note: Running `python main.py` without the `--gui` flag will default to the invisible CLI mode).*

---

## 📂 Project Structure Overview

- `/app/ui/desktop.py`: The custom JARVIS Tkinter Canvas UI.
- `/app/vision/recognizer.py`: The PyTorch and OpenCV face/emotion tracking logic.
- `/app/agents/agent.py`: The core controller that merges sensory data, memory, and LLM tool execution.
- `/app/conversation/chat.py`: The LLM Provider configuring the Groq LLaMA-3 70B connection.
- `/configs/personality.yaml`: The system prompt defining Pippo's sassy, emotional, and religious awareness.
