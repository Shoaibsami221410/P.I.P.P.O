# NOVA AI PET (P.I.P.P.O.) — Complete Technical Architecture & Project Guide

> **P.I.P.P.O.** = *Personal Intelligent Predictive & Proactive Operator*  
> **Repository:** `NOVA_AI_PET`  
> **Target User:** Ahmed Sami (আহমেদ সামি)  
> **Platform:** Windows Desktop / Cross-Platform Web PWA (Phone & Desktop)  
> **Primary Technology Stack:** Python 3.10+, FastAPI, PyTorch, OpenCV, CustomTkinter, Vanilla JS/Tailwind CSS, SQLite, Google Gemini REST API & Groq LLM API.

---

## 1. Executive Summary & Vision

**NOVA AI PET (Pippo)** is a self-aware, emotionally expressive, multimodal AI companion and autonomous desktop pet. Rather than acting as a standard, sterile chatbot assistant, Pippo is designed to behave like a living digital pet living inside the user's laptop:
- **He has a personality:** Witty, empathetic, opinionated, culturally aware, and bilingual (Bengali, phonetic Banglish, and English).
- **He has physical senses:** He continuously observes through the webcam (detecting the user's identity and emotional state), monitors his laptop body (battery percentage, CPU load, active foreground window), and checks the user's clipboard for context.
- **He is culturally & religiously grounded:** Tracks Islamic prayer times using Hanafi methodology (Aladhan API) for Dhaka, Bangladesh, and reminds Sami naturally.
- **He is an active operator:** Rather than just conversing, Pippo runs autonomous tools to fetch live web data, play YouTube videos in an interactive player, run financial and mathematical simulations, and lock the workstation if an unauthorized intruder appears.

---

## 2. System Architecture & High-Level Flow

```
                      +---------------------------------------+
                      |               USER                     |
                      |   (Voice / Webcam / Chat UI / PWA)    |
                      +-------------------+-------------------+
                                          |
        +---------------------------------+---------------------------------+
        |                                 |                                 |
        v                                 v                                 v
+------------------+            +------------------+             +-------------------+
|  VISION ENGINE   |            |  SENSORY ENGINE  |             |  USER INPUT (WS)  |
| - OpenCV Haar    |            | - psutil (Batt/  |             | - FastAPI Web     |
| - InceptionResnet|            |   CPU load)      |             |   Socket Server   |
| - MobileNetV2    |            | - Active Window  |             | - Desktop HUD     |
|   Emotion Classif|            | - Privacy Clipbd |             |   (Tkinter Canvas)|
+--------+---------+            +--------+---------+             +---------+---------+
         |                               |                                 |
         +-------------------------------+---------------------------------+
                                         |
                                         v
                         +-------------------------------+
                         |      NOVA AGENT CONTROLLER    |
                         |        (app/agents/agent.py)   |
                         +---------------+---------------+
                                         |
               +-------------------------+-------------------------+
               |                                                   |
               v                                                   v
+-------------------------------+                 +---------------------------------+
|      MEMORY SUBSYSTEM         |                 |       PROACTIVE GROUNDING       |
| - SQLite (nova_ai.db)         |                 | - Banglish Entity Normalizer    |
| - Short-Term Conversation     |                 | - Live DuckDuckGo Search        |
| - Long-Term Key-Value Facts   |                 | - Entity / Sports / News Parser |
+---------------+---------------+                 +----------------+----------------+
                |                                                  |
                +------------------------+-------------------------+
                                         |
                                         v
                         +-------------------------------+
                         |       LLM PROVIDER LAYER      |
                         |   (app/conversation/chat.py)  |
                         | - GeminiProvider (REST+SSE)   |
                         | - OpenAIProvider (Groq LPU)   |
                         +---------------+---------------+
                                         |
                       +-----------------+-----------------+
                       |                                   |
                       v                                   v
        +-------------------------------+  +-------------------------------+
        |        TOOL EXECUTION         |  |       STREAMING RESPONSE      |
        | - OpenWeatherMap API          |  | - SSE Real-time Token Chunks  |
        | - yt-dlp Interactive Player   |  | - [MOOD: <Mood>] Extraction   |
        | - Market Investment Predictor |  | - Native TTS (EdgeTTS Nabanita|
        | - Monte Carlo Simulator       |  |   Neural for Bengali/English) |
        | - Workstation Screen Locker   |  +---------------+---------------+
        +---------------+---------------+                  |
                        |                                  |
                        +-----------------+----------------+
                                          |
                                          v
                         +-------------------------------+
                         |      FRONTEND CLIENTS         |
                         | 1. Web PWA Dashboard (Port 80)|
                         | 2. Sci-Fi Canvas HUD (Tkinter)|
                         +-------------------------------+
```

---

## 3. Detailed Component Breakdown

### 3.1. Vision & Biometrics Subsystem (`app/vision/` & `ml/`)
- **Face Detection:** Real-time face localization using OpenCV Haar Cascades (`haarcascade_frontalface_default.xml`).
- **Identity Recognition:** Extracts 512-dimensional facial embeddings using `facenet_pytorch.InceptionResnetV1` (pretrained on VGGFace2). Compares cosine similarity against saved facial biometric embeddings in `ml/models/known_faces.pt`.
- **Emotion Recognition:** Custom PyTorch deep learning classifier (`ml/models/emotion_model.pth`) fine-tuned from MobileNetV2 on a multi-class facial expression dataset. Classes: `Angry`, `Happy`, `Sad`, `Surprise`, `Neutral`.
- **Hardware Port Hunting:** Automatically iterates through camera indexes (`0..3`) with fallback mechanisms to bypass virtual or broken camera drivers and lock directly onto the physical laptop webcam.
- **Intruder Defense:** When an unknown face is detected, the agent raises alert level, changes mood to angry/alert, and is authorized to execute the `lock_workstation` tool.

### 3.2. Hardware & Sensory Context Engine (`app/agents/agent.py`)
In every interaction turn, the agent gathers real-time physical environmental metrics before querying the LLM:
1. **Battery & Power:** Live battery percentage and charging state via `psutil.sensors_battery()`.
2. **CPU Stress:** Real-time CPU utilization percent via `psutil.cpu_percent()`.
3. **Active OS Window:** Uses Windows Win32 ctypes API (`GetForegroundWindow`, `GetWindowTextW`) to detect the window title the user is currently working on.
4. **Clipboard Inspector with Privacy Shield:** Uses `pyperclip` to inspect recently copied text. Protects user privacy by automatically detecting and redacting API keys, passwords, and security tokens (`[REDACTED FOR PRIVACY]`).
5. **Geolocation & Hanafi Prayer Times:**
   - Detects external city/country via `ipinfo.io`.
   - Fetches daily prayer timings (Fajr, Dhuhr, Asr, Maghrib, Isha) via `api.aladhan.com` using `school=1` (Hanafi Asr calculation).
   - Computes time remaining until the next prayer and subtly warns the user if prayer time is within 15 minutes.

### 3.3. Brain & LLM Architecture (`app/conversation/chat.py`)
Implements a polymorphic provider abstraction via `BaseLLMProvider`:
- **`GeminiProvider` (Active Default):**
  - Uses direct HTTP REST endpoints against `https://generativelanguage.googleapis.com/v1beta/models/`:
    - Primary Model: `gemini-3.5-flash-lite` (latency ~1.3s).
    - Fallback Model: `gemini-3-flash-preview`.
  - Supports SSE streaming via `:streamGenerateContent?alt=sse`.
  - Converts standard OpenAPI schemas into Gemini's `function_declarations` structure, automatically sanitizing complex union types (e.g. `type: ["number", "null"]` -> `NUMBER`).
  - Handles multi-turn tool loops up to 5 turns, executing functions and submitting `functionResponse` blocks back to the model.
- **`OpenAIProvider` (Groq Acceleration):**
  - Connects to Groq's high-speed LPU API (`https://api.groq.com/openai/v1`).
  - Primary models: `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`.
  - Built-in multi-model fallback on rate limits (HTTP 429) or decommissioning.

### 3.4. Tools & Skills Catalog (`app/actions/`)
All tools are exposed to the LLM via JSON function schemas and executed dynamically via Python signature inspection:
1. **`get_weather(city: str)`:** Real-time temperature, humidity, and weather conditions using the OpenWeatherMap API.
2. **`play_youtube_video(query: str)`:** Queries YouTube via `yt-dlp` or web scraping, extracts video ID, and embeds an interactive media player in the web UI via `[YOUTUBE_PLAY: <id>]`.
3. **`search_web(query: str)`:** Real-time web search engine powered by `ddgs` (DuckDuckGo). Integrates `optimize_search_query()`, which uses the LLM to convert typo-ridden Bengali/Banglish questions into 2-3 clean English search keyword queries.
4. **`analyze_market_investment(company_or_ticker, investment_amount, years)`:** Stock/asset investment calculator supporting natural language company names in Bengali (অ্যাপেল, টেসলা, ইত্যাদি). Computes historical CAGR, projected valuation, risk index, and volatility.
5. **`run_predictive_simulation(target_metric, base_value, time_horizon_years, ...)`:** Multi-scenario Monte Carlo prediction engine calculating expected, optimistic, and pessimistic trajectories.
6. **`calculate_math(expression: str)`:** Safe mathematical evaluator.
7. **`save_memory(key, value)` / `delete_memory(key)`:** Long-term memory store backed by SQLite.
8. **`lock_workstation()`:** Invokes `ctypes.windll.user32.LockWorkStation()` to lock the Windows PC upon security breach.

### 3.5. Dual User Interface (UI) Layer
1. **Web PWA Dashboard (`app/ui/web/` & `app/api/server.py`):**
   - Built with HTML5, Tailwind CSS, and Vanilla JavaScript.
   - PWA ready: Includes `manifest.json` and `sw.js` for full-screen installation on mobile phones (Android / iOS) without app store friction.
   - Real-time WebSocket connection (`/ws/chat`) supporting token streaming.
   - Live Webcam Feed (`/video_feed`) streamed as MJPEG multipart stream.
   - Interactive SVG dynamic expression avatars: Happy, Sad, Angry, Surprised, Curious.
   - Embedded responsive YouTube player component with custom mute/pause toggles.
2. **Sci-Fi Desktop HUD (`app/ui/desktop.py`):**
   - Pure Python CustomTkinter implementation styled after a Cyan J.A.R.V.I.S interface.
   - 120-bar mathematical audio equalizer reacting via sine waves to speaker audio.
   - Real-time Canvas EKG heartbeat line.

### 3.6. Speech & Audio Engine (`app/audio/`)
- **Speech-to-Text (STT):** Offline recognition via lightweight `vosk` model (`app/audio/vosk_model/`) and online recognition via Google Speech Recognition (`bn-BD` / `en-US`).
- **Text-to-Speech (TTS):** Natural, human-like voice synthesis using Microsoft Edge TTS (`edge-tts`) with `bn-BD-NabanitaNeural` (Bengali) and `en-US-ChristopherNeural` (English).

---

## 4. Directory & File Structure

```
d:\applications\NOVA_AI_PET\
├── .env                         # API keys (Gemini, Groq, OpenWeather) & Provider configuration
├── main.py                      # Main entrypoint (--web, --gui, or CLI default)
├── requirements.txt             # Python dependencies
├── nova_ai.db                   # SQLite database (conversations, long-term memory)
├── configs/
│   └── personality.yaml         # Pippo's persona, Banglish rules, cognitive philosophy
├── app/
│   ├── actions/                 # Registered tools & execution functions
│   │   ├── calculator.py        # Safe math evaluation
│   │   ├── market_analyzer.py   # Stock investment & return computation
│   │   ├── memory_tool.py       # Memory persistence tools
│   │   ├── predictor.py         # Monte Carlo predictive simulation
│   │   ├── system.py            # Windows workstation locking
│   │   ├── weather.py           # OpenWeatherMap integration
│   │   ├── web_search.py        # DuckDuckGo search + Bengali query optimizer
│   │   └── youtube.py           # yt-dlp YouTube video streamer
│   ├── agents/
│   │   └── agent.py             # NovaAgent controller, sensory builder & proactive grounding
│   ├── api/
│   │   └── server.py            # FastAPI backend, WebSocket /ws/chat & /video_feed
│   ├── audio/
│   │   ├── listener.py          # Vosk & Google STT
│   │   └── speaker.py           # Edge-TTS speech synthesizer
│   ├── conversation/
│   │   ├── chat.py              # LLM Provider abstractions (Gemini REST & Groq OpenAI)
│   │   └── personality.py       # Personality loader & prompt formatter
│   ├── core/
│   │   ├── config.py            # Pydantic BaseSettings configuration
│   │   └── logging.py           # Rich-formatted application logging
│   ├── database/
│   │   ├── models.py            # SQLAlchemy database tables
│   │   └── repository.py        # DB CRUD operations
│   ├── memory/
│   │   └── memory_manager.py    # Short-term sliding window & long-term facts
│   ├── ui/
│   │   ├── desktop.py           # CustomTkinter Cyan HUD interface
│   │   └── web/                 # Web PWA frontend (index.html, sw.js, static assets)
│   └── vision/
│       └── recognizer.py        # OpenCV + PyTorch FaceNet + MobileNetV2 Emotion model
└── ml/
    ├── train_vision.py          # PyTorch training script for custom emotion model
    └── models/
        ├── emotion_model.pth    # Trained MobileNetV2 PyTorch weights
        └── known_faces.pt       # User biometric embeddings
```

---

## 5. Key Design Principles & Constraints

1. **User Identity:** The primary user is strictly **Ahmed Sami (আহমেদ সামি)**. Pippo must never call him by sports player names or stranger aliases.
2. **Bengali & Banglish Fluency:** Pippo fluently parses informal Banglish shorthand (`tmr` = তোমার, `amr` = আমার, `kemon` = কেমন, `koro` = করো).
3. **No Hallucinated URLs:** Pippo never hallucinates fake YouTube or web URLs. All media requests must execute `play_youtube_video` to load in the UI.
4. **Internal Computation Philosophy:** For finance, investments, or predictions, Pippo does not give vague advice. He gathers live metrics, computes numbers internally, and provides realistic upside/downside analysis.
5. **Fast Response Latency:** Responses must begin streaming under 1.5 seconds. REST-based HTTP calls with SSE streaming prevent socket freezing on Windows.

---

## 6. How to Run the Project

### Start Web PWA Dashboard (Recommended):
```powershell
.\venv\Scripts\activate
python main.py --web
```
- Open in browser on desktop: `http://localhost:8000`
- Open on mobile phone (connected to same Wi-Fi): `http://<YOUR_PC_LOCAL_IP>:8000`
- In mobile Chrome or Safari, tap **"Add to Home Screen"** to install Pippo as a standalone app.

### Start Native Sci-Fi Desktop GUI:
```powershell
python main.py --gui
```

---

## 7. Upcoming Roadmap & Expansion Ideas (For ChatGPT Prompting)

You can share this document with ChatGPT, Claude, or any LLM to generate prompts and code for future modules:
1. **Local Voice Pipeline (Wake-Word & Duplex Audio):** Adding an offline wake-word listener ("Hey Pippo") using OpenWakeWord and full-duplex live voice streaming.
2. **Mobile Hardware Robot Node:** Migrating Pippo's brain to communicate with an ESP32 or Raspberry Pi robotics chassis over WebSockets or MQTT (moving head, servo pan/tilt, robotic wheels).
3. **Autonomous Agentic Routines (Proactive Cron):** Pippo speaking up autonomously when Sami is working late, when battery drops below 15%, or when Salah prayer time starts, without waiting for the user to prompt him first.
4. **Local Vector Memory (RAG):** Upgrading SQLite keyword memory to a local vector store (ChromaDB / FAISS) for semantic recall of past conversations and personal notes.
5. **Custom 3D / Spline Avatar:** Replacing 2D SVG faces with an interactive Three.js 3D robotic companion model that reacts to mouse position, facial expressions, and speech visemes.
