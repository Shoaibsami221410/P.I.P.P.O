import speech_recognition as sr
import openai
from app.core.config import settings
import json

class Listener:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        
        # OPTIMIZATIONS FOR CLEARER VOICE CAPTURE
        # 1. Lower pause_threshold so Pippo replies faster when you stop talking
        self.recognizer.pause_threshold = 1.0 
        
        # 2. Set strict base energy threshold to completely ignore laptop fan noise
        self.recognizer.energy_threshold = 300
        
        # 3. Disable dynamic threshold so it doesn't accidentally lower itself to fan volume
        self.recognizer.dynamic_energy_threshold = False
        
        self.microphone = sr.Microphone()
        
        # We initialize the OpenAI client but point it to Groq's insanely fast servers
        self.client = openai.OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url="https://api.groq.com/openai/v1"
        )
        
        # FIXED: Removed the permanent microphone lock that was causing OS-level conflicts with Vosk
        with self.microphone as source:
            print("[System] Adjusting for ambient noise... please wait.")
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
        
        # Initialize Vosk offline model for wake word
        import vosk
        import os
        import json
        model_path = os.path.join(os.path.dirname(__file__), "vosk_model")
        if os.path.exists(model_path):
            print("[System] Loading Vosk Offline Neural Net...")
            self.vosk_model = vosk.Model(model_path)
            self.vosk_recognizer = vosk.KaldiRecognizer(self.vosk_model, 16000)
        else:
            self.vosk_model = None
            print("[System] Warning: Vosk model not found. Wake word disabled.")

    def listen_for_wake_word(self):
        """Continuously listens offline using Vosk for 'pippo'."""
        if not self.vosk_model:
            return False
            
        print("\n[System] (Offline) Waiting for wake word 'Pippo'...")
        # We need raw audio bytes for Vosk
        import pyaudio
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=8000)
        stream.start_stream()
        
        while True:
            try:
                data = stream.read(4000, exception_on_overflow=False)
                
                # Check both full results and partial results for instant response
                text = ""
                if self.vosk_recognizer.AcceptWaveform(data):
                    result = json.loads(self.vosk_recognizer.Result())
                    text = result.get("text", "").lower()
                else:
                    partial = json.loads(self.vosk_recognizer.PartialResult())
                    text = partial.get("partial", "").lower()
                
                # Broadened phonetic catch-all for "Pippo"
                wake_words = ["pippo", "people", "hippo", "paper", "pipo", "keepo", "beep", "peep", "fifa", "fipo"]
                
                if any(w in text for w in wake_words):
                    stream.stop_stream()
                    stream.close()
                    p.terminate()
                    print(f"\n[System] WAKE WORD DETECTED! (Heard: '{text}')")
                    return True
            except Exception as e:
                print(f"[System] Wake word loop error: {e}")
                return False

    def listen(self):
        print("\n[System] (Online) Listening for command...")
        try:
            with self.microphone as source:
                # Capture audio safely
                audio = self.recognizer.listen(source, timeout=10, phrase_time_limit=15)
                
            print("[System] Processing speech with Google Multilingual Engine...")
            
            # 🚀 ULTIMATE FIX: We are swapping out Whisper for Google's native Speech-to-Text
            # Google has the world's best Bengali/English (Banglish) dataset.
            # language="bn-BD" allows it to perfectly catch both pure Bengali and English commands.
            text = self.recognizer.recognize_google(audio, language="bn-BD")
                
            text = text.strip()
            
            if len(text) < 2:
                return None
                
            return text
            
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            print("[System] Google Speech could not understand audio.")
            return None
        except Exception as e:
            print(f"[System] Transcription Error: {e}")
            return None
