from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import os
import uvicorn
import json
from app.agents.agent import NovaAgent
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="Pippo Web UI")

# Mount the web directory for static files
WEB_DIR = os.path.join(os.path.dirname(__file__), '..', 'ui', 'web')
app.mount("/static", StaticFiles(directory=os.path.join(WEB_DIR, 'static')), name="static")

agent = None

@app.on_event("startup")
async def startup_event():
    global agent
    agent = NovaAgent()
    agent.memory.start_new_conversation()

@app.get("/")
async def get_index():
    index_path = os.path.join(WEB_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"})

from fastapi.responses import FileResponse

@app.get("/sw.js")
async def get_sw():
    return FileResponse(os.path.join(WEB_DIR, "sw.js"), media_type="application/javascript")

@app.get("/favicon.ico")
async def get_favicon():
    return FileResponse(os.path.join(WEB_DIR, "static", "icon-192.png"), media_type="image/png")

from fastapi.responses import StreamingResponse, Response
import edge_tts
import io
import re
from gtts import gTTS

# High-speed in-memory TTS cache
TTS_CACHE = {}

@app.get("/tts")
async def tts_endpoint(text: str):
    if not text or not text.strip():
        return Response(status_code=204)
        
    # Clean text from markdown, tags, and special symbols
    clean_text = re.sub(r'\[.*?\]', '', text)
    clean_text = re.sub(r'[\*\_#`]', '', clean_text)
    clean_text = re.sub(r'(\d+)\.(\d+)', r'\1 point \2', clean_text)
    clean_text = re.sub(r'(\d+):(\d+)', r'\1 ta \2', clean_text)
    clean_text = clean_text.replace("%", " percent").strip()
    
    if not clean_text:
        return Response(status_code=204)

    # 1. Instant Cache Hit (0.001s)
    if clean_text in TTS_CACHE:
        return Response(content=TTS_CACHE[clean_text], media_type="audio/mpeg")

    # 2. Fast Google Text-to-Speech (~0.35s - 0.5s)
    try:
        def generate_gtts():
            fp = io.BytesIO()
            tts = gTTS(text=clean_text, lang='bn')
            tts.write_to_fp(fp)
            fp.seek(0)
            return fp.read()
        
        audio_data = await run_in_threadpool(generate_gtts)
        if audio_data:
            if len(TTS_CACHE) > 200:
                TTS_CACHE.clear()
            TTS_CACHE[clean_text] = audio_data
            return Response(content=audio_data, media_type="audio/mpeg")
    except Exception as gtts_err:
        print(f"[Fast gTTS Error] {gtts_err}. Falling back to Edge-TTS...")

    # 3. High-quality Edge-TTS Fallback
    try:
        communicate = edge_tts.Communicate(clean_text, "bn-BD-NabanitaNeural", rate="+10%")
        chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        if chunks:
            audio_bytes = b"".join(chunks)
            if len(TTS_CACHE) > 200:
                TTS_CACHE.clear()
            TTS_CACHE[clean_text] = audio_bytes
            return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as edge_err:
        print(f"[Edge-TTS Fallback Error] {edge_err}")
        return Response(status_code=204)

import cv2
import time

@app.get("/video_feed")
def video_feed():
    def frame_generator():
        while True:
            if agent and hasattr(agent, 'vision') and agent.vision:
                frame = agent.vision.get_latest_frame()
                if frame is not None:
                    display_frame = frame.copy()
                    if hasattr(agent.vision, 'latest_face_rect') and agent.vision.latest_face_rect:
                        x, y, w, h = agent.vision.latest_face_rect
                        ident = getattr(agent.vision, 'latest_identity', None)
                        emo = getattr(agent.vision, 'latest_emotion', '')
                        color = (0, 255, 0) if ident not in [None, "Unknown Person"] else (0, 0, 255)
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                        label = f"{ident or 'Face'}: {emo or ''}"
                        cv2.putText(display_frame, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    ret, jpeg = cv2.imencode('.jpg', display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ret:
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            time.sleep(0.06)
            
    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/pet/state")
def get_pet_state():
    emotion = "neutral"
    if agent and hasattr(agent, 'vision') and agent.vision:
        emotion, _, _, _ = agent.vision.get_current_emotion()
    mood = getattr(agent, "current_mood", emotion or "neutral")
    return {"emotion": (mood or "neutral").lower()}

from starlette.concurrency import run_in_threadpool

import psutil
import asyncio

@app.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    
    from app.computation.execution_manager import execution_manager
    
    def on_computation_event(payload):
        try:
            asyncio.run_coroutine_threadsafe(websocket.send_json(payload), loop)
        except Exception:
            pass

    execution_manager.register_event_listener(on_computation_event)
    
    async def send_telemetry():
        while True:
            try:
                if agent and hasattr(agent, 'vision') and agent.vision:
                    emotion, identity, vision_status, conf = agent.vision.get_current_emotion()
                else:
                    emotion, identity, vision_status, conf = "neutral", None, "OK", 0
                    
                battery = psutil.sensors_battery()
                batt_percent = battery.percent if battery else 100
                cpu = psutil.cpu_percent(interval=None)
                ram = psutil.virtual_memory().percent
                
                await websocket.send_json({
                    "type": "telemetry",
                    "cpu": cpu,
                    "ram": ram,
                    "battery": batt_percent,
                    "identity": identity if identity else "Searching...",
                    "confidence": int(conf) if conf else 0,
                    "vision_status": vision_status,
                    "live_emotion": emotion.lower() if emotion else "neutral"
                })
            except Exception:
                break
            await asyncio.sleep(1)

    telemetry_task = asyncio.create_task(send_telemetry())
    
    global agent
    if agent is None:
        agent = NovaAgent()
        agent.memory.start_new_conversation()
        
    try:
        while True:
            data = await websocket.receive_text()
            user_msg = data.strip()
            
            if not user_msg:
                continue
            
            try:
                response_text = await run_in_threadpool(agent.process_message, user_msg)
            except Exception as proc_err:
                print(f"[Error processing message]: {proc_err}")
                response_text = "আমি দুঃখিত, আপনার বার্তাটি প্রক্রিয়া করতে সমস্যা হয়েছে। অনুগ্রহ করে আবার চেষ্টা করুন।"
                
            mood = getattr(agent, "current_mood", "neutral")
            try:
                await websocket.send_json({
                    "type": "chat",
                    "response": response_text,
                    "emotion": mood.lower() if mood else "neutral"
                })
            except Exception as send_err:
                print(f"[Error sending response over websocket]: {send_err}")
                break
                
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket session error: {e}")
    finally:
        execution_manager.unregister_event_listener(on_computation_event)
        telemetry_task.cancel()
        print("Client disconnected from chat.")

def start_server():
    import webbrowser
    import threading
    import time
    
    def open_browser():
        time.sleep(1.2)
        webbrowser.open("http://localhost:8000")
        
    threading.Thread(target=open_browser, daemon=True).start()
    print("Starting Pippo Web Server on http://localhost:8000 ...")
    uvicorn.run("app.api.server:app", host="0.0.0.0", port=8000, reload=False, h11_max_incomplete_event_size=65536)
