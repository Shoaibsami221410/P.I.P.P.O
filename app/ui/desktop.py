import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
import threading
import os
import math
import random
import time
from app.audio.listener import Listener
from app.audio.speaker import Speaker

class NovaDesktopApp(ctk.CTk):
    def __init__(self, agent):
        super().__init__()
        
        self.agent = agent
        self.title("P.I.P.P.O. - J.A.R.V.I.S UI")
        self.geometry("1400x800")
        
        # --- ICE BLUE / CYAN JARVIS PALETTE ---
        ctk.set_appearance_mode("dark")
        self.bg_color = "#01080c"
        self.primary = "#00d4ff"     # Bright Ice Blue
        self.secondary = "#005f8f"   # Deep Blue
        self.highlight = "#b3efff"   # Almost White
        self.panel_bg = "#031521"
        
        self.configure(fg_color=self.bg_color)
        
        # State Variables for Animation
        self.is_speaking = False
        self.audio_bars = []
        self.ekg_offset = 0
        self.ring_rotation = 0
        self.transition_progress = 0.0 # 0.0 (idle) to 1.0 (fully expanded)
        
        # --- HEADER ---
        self.header = ctk.CTkFrame(self, fg_color="transparent", height=40)
        self.header.pack(fill="x", padx=40, pady=(10,0))
        
        ctk.CTkLabel(self.header, text="[SYS] UPLINK_ACTIVE", text_color=self.primary, font=("Courier", 14, "bold")).pack(side="left")
        ctk.CTkLabel(self.header, text="SECURITY_LEVEL: OMEGA", text_color=self.primary, font=("Courier", 14, "bold")).pack(side="right")
        
        # Divider
        div = ctk.CTkFrame(self, fg_color=self.secondary, height=2)
        div.pack(fill="x", padx=40, pady=(5, 10))

        # --- MAIN LAYOUT ---
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.pack(fill="both", expand=True, padx=40, pady=20)
        
        self.main_frame.grid_columnconfigure(0, weight=1, minsize=350)
        self.main_frame.grid_columnconfigure(1, weight=2, minsize=500)
        self.main_frame.grid_columnconfigure(2, weight=1, minsize=350)
        self.main_frame.grid_rowconfigure(0, weight=1)

        # --- LEFT PANEL: BIOMETRICS ---
        self.left_panel = ctk.CTkFrame(self.main_frame, fg_color=self.panel_bg, border_width=1, border_color=self.secondary, corner_radius=0)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 20))
        
        ctk.CTkLabel(self.left_panel, text="BIOMETRICS", font=("Courier", 18, "bold"), text_color=self.highlight).pack(anchor="w", padx=20, pady=(20, 10))
        ctk.CTkFrame(self.left_panel, fg_color=self.primary, height=1).pack(fill="x", padx=20, pady=(0, 20))
        
        # Hidden Camera feed (we only process it)
        self.identity_label = self._create_bio_card("TARGET IDENTITY", "SCANNING...")
        self.emotion_label = self._create_bio_card("EMOTIONAL STATE", "N/A")
        self.confidence_label = self._create_bio_card("SYSTEM CONFIDENCE", "0.0%")
        
        # EKG Canvas
        self.ekg_canvas = ctk.CTkCanvas(self.left_panel, height=80, bg="#010a12", highlightthickness=1, highlightbackground=self.secondary)
        self.ekg_canvas.pack(fill="x", padx=20, pady=30)

        # --- CENTER PANEL: THE CORE ---
        self.center_panel = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.center_panel.grid(row=0, column=1, sticky="nsew")
        
        # Canvas for the massive JARVIS Core
        self.core_size = 500
        self.core_canvas = ctk.CTkCanvas(self.center_panel, width=self.core_size, height=self.core_size, bg=self.bg_color, highlightthickness=0)
        self.core_canvas.place(relx=0.5, rely=0.5, anchor="center")
        
        self._init_core_canvas()

        # --- RIGHT PANEL: COMMLINK ---
        self.right_panel = ctk.CTkFrame(self.main_frame, fg_color=self.panel_bg, border_width=1, border_color=self.secondary, corner_radius=0)
        self.right_panel.grid(row=0, column=2, sticky="nsew", padx=(20, 0))
        
        ctk.CTkLabel(self.right_panel, text="COMMLINK LOG", font=("Courier", 18, "bold"), text_color=self.highlight).pack(anchor="w", padx=20, pady=(20, 10))
        ctk.CTkFrame(self.right_panel, fg_color=self.primary, height=1).pack(fill="x", padx=20, pady=(0, 10))
        
        # Terminal Box
        self.chat_box = ctk.CTkTextbox(self.right_panel, wrap="word", state="disabled", fg_color="transparent", text_color=self.primary, font=("Courier", 13))
        self.chat_box.pack(expand=True, fill="both", padx=10, pady=10)
        self._append_sys_msg("Establishing secure uplink...")
        self._append_sys_msg("Biometric engine loaded in background.")
        
        # Input Area
        self.input_frame = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        self.input_frame.pack(fill="x", padx=20, pady=20)
        
        self.text_input = ctk.CTkEntry(self.input_frame, placeholder_text="AWAITING COMMAND...", font=("Courier", 14), fg_color="#010a12", border_color=self.secondary, corner_radius=0, height=45)
        self.text_input.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.text_input.bind("<Return>", self.send_text_input)
        
        self.mic_btn = ctk.CTkButton(self.input_frame, text="🎙 SPEAK", font=("Courier", 14, "bold"), fg_color="transparent", border_width=1, border_color=self.primary, hover_color=self.secondary, text_color=self.primary, corner_radius=0, width=100, height=45, command=self.start_voice_input)
        self.mic_btn.pack(side="right")

        # --- System Engine ---
        self.listener = Listener()
        self.speaker = Speaker()
        
        self.interaction_complete_event = threading.Event()
        
        # --- ACI FRIDAY/JARVIS Event Telemetry ---
        from app.computation.execution_manager import execution_manager
        def on_aci_event(payload):
            ev = payload.get("event", "")
            details = payload.get("details", {})
            engine = details.get("domain") or details.get("engine", "")
            dur = details.get("duration_ms")
            msg = f"[ACI CORE]: {ev}"
            if engine:
                msg += f" [{engine}]"
            if dur:
                msg += f" ({dur:.1f}ms)"
            self.after(0, self._append_sys_msg, msg)

        execution_manager.register_event_listener(on_aci_event)
        
        # Start background loops
        self.update_camera()
        self.animate_ui()
        
        # Start offline wake word engine
        threading.Thread(target=self._wake_word_loop, daemon=True).start()


    def _create_bio_card(self, title, value):
        frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        frame.pack(fill="x", padx=20, pady=10)
        
        # Accent line
        ctk.CTkFrame(frame, fg_color=self.primary, width=3).pack(side="left", fill="y", padx=(0, 10))
        
        inner = ctk.CTkFrame(frame, fg_color="transparent")
        inner.pack(side="left", fill="both", expand=True)
        
        ctk.CTkLabel(inner, text=title, font=("Courier", 10), text_color=self.highlight).pack(anchor="w")
        val_label = ctk.CTkLabel(inner, text=value, font=("Courier", 24, "bold"), text_color="white")
        val_label.pack(anchor="w")
        return val_label

    def _init_core_canvas(self):
        cx, cy = self.core_size//2, self.core_size//2
        
        # Draw static decorative outer rings
        self.core_canvas.create_oval(cx-230, cy-230, cx+230, cy+230, outline=self.secondary, width=1, dash=(5, 10))
        self.core_canvas.create_oval(cx-210, cy-210, cx+210, cy+210, outline=self.secondary, width=2, dash=(100, 20, 10, 20))
        
        self.spin_ring = self.core_canvas.create_oval(cx-180, cy-180, cx+180, cy+180, outline=self.primary, width=1, dash=(50, 100))
        
        # Audio Equalizer Bars (120 of them)
        self.num_bars = 120
        self.bar_radius = 120
        for i in range(self.num_bars):
            angle = math.radians(i * (360 / self.num_bars))
            # Precalculate normals for pushing outwards
            nx, ny = math.cos(angle), math.sin(angle)
            # Store [id, nx, ny, base_x, base_y]
            bx = cx + nx * self.bar_radius
            by = cy + ny * self.bar_radius
            bar_id = self.core_canvas.create_line(bx, by, bx + nx*5, by + ny*5, fill=self.highlight, width=2)
            self.audio_bars.append({
                'id': bar_id, 'nx': nx, 'ny': ny, 'bx': bx, 'by': by
            })
            
        # The central Entity Orb
        self.orb_radius = 40
        self.core_orb = self.core_canvas.create_oval(cx-self.orb_radius, cy-self.orb_radius, cx+self.orb_radius, cy+self.orb_radius, fill="#011a26", outline=self.primary, width=2, dash=(20,5))
        
        # The Hidden PIPPO Text
        self.core_text = self.core_canvas.create_text(cx, cy, text="P.I.P.P.O.", fill="white", font=("Courier", 2, "bold"), state="hidden")

    # --- ANIMATION LOOP ---
    def animate_ui(self):
        # 1. Animate EKG
        self.ekg_canvas.delete("ekg")
        w, h = self.ekg_canvas.winfo_width(), self.ekg_canvas.winfo_height()
        if w > 1:
            self.ekg_offset = (self.ekg_offset + 10) % w
            y = h // 2
            
            points = []
            for x in range(w):
                # Fake heartbeat spike
                distance_from_pulse = abs(x - self.ekg_offset)
                if distance_from_pulse < 20:
                    spike = math.sin((20 - distance_from_pulse) * 0.3) * 30
                    points.append(x)
                    points.append(y - spike)
                else:
                    points.append(x)
                    points.append(y)
            
            if len(points) >= 4:
                self.ekg_canvas.create_line(points, fill=self.primary, width=2, tags="ekg")

        # 2. Animate Core Transition (Expanding/Collapsing)
        if self.is_speaking:
            self.transition_progress = min(1.0, self.transition_progress + 0.1)
        else:
            self.transition_progress = max(0.0, self.transition_progress - 0.1)
            
        cx, cy = self.core_size//2, self.core_size//2
        
        # Scale the orb
        current_orb_r = 40 + (self.transition_progress * 80) # Expands from 40 to 120
        self.core_canvas.coords(self.core_orb, cx-current_orb_r, cy-current_orb_r, cx+current_orb_r, cy+current_orb_r)
        
        # Show/Hide Text
        if self.transition_progress > 0.5:
            font_size = int(10 + (self.transition_progress * 18))
            self.core_canvas.itemconfig(self.core_text, state="normal", font=("Courier", font_size, "bold"))
        else:
            self.core_canvas.itemconfig(self.core_text, state="hidden")

        # 3. Animate Audio Bars
        t = time.time() * 5
        for i, bar in enumerate(self.audio_bars):
            # Base length
            length = 5
            
            if self.is_speaking:
                # Sine wave mixed with random noise for realistic equalizer
                wave = math.sin(t + (i / 5)) * 15
                noise = random.random() * 25
                length = 10 + abs(wave) + noise
            
            nx, ny = bar['nx'], bar['ny']
            bx, by = bar['bx'], bar['by']
            
            # The inner starting point of the line gets pushed out during transition!
            push_out = self.transition_progress * 40
            start_x = bx + nx * push_out
            start_y = by + ny * push_out
            
            end_x = start_x + nx * length
            end_y = start_y + ny * length
            
            self.core_canvas.coords(bar['id'], start_x, start_y, end_x, end_y)
            
            if length > 35:
                self.core_canvas.itemconfig(bar['id'], fill="white")
            else:
                self.core_canvas.itemconfig(bar['id'], fill=self.highlight)

        self.after(50, self.animate_ui)

    # --- HARDWARE LOOPS ---
    def update_camera(self):
        frame = self.agent.vision.get_latest_frame()
        if frame is not None:
            emotion, identity, status, conf = self.agent.vision.get_current_emotion()
            
            if status == "OK" and identity and emotion:
                self.identity_label.configure(text=f"{identity.upper()}", text_color="white")
                self.emotion_label.configure(text=f"{emotion.upper()}", text_color="white")
                self.confidence_label.configure(text=f"{conf:.1f}%", text_color="white")
            elif status == "EMPTY_ROOM":
                self.identity_label.configure(text="EMPTY ROOM", text_color=self.secondary)
                self.emotion_label.configure(text="N/A", text_color=self.secondary)
                self.confidence_label.configure(text="0.0%", text_color=self.secondary)
            elif status == "BLIND":
                self.identity_label.configure(text="BLIND", text_color="#ef4444")
                self.emotion_label.configure(text="N/A", text_color="#ef4444")
                
        self.after(100, self.update_camera)
        
    # --- INTERACTION ---
    def _append_sys_msg(self, msg):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", f"> {msg}\n")
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")
        
    def send_text_input(self, event=None):
        text = self.text_input.get().strip()
        if not text:
            return
        
        self.text_input.delete(0, "end")
        self._handle_user_input(text)
        
    def _wake_word_loop(self):
        import time
        while True:
            try:
                # Block and wait for "Pippo" offline
                woke = self.listener.listen_for_wake_word()
                
                if woke:
                    if self.is_speaking:
                        # BARGE-IN TRIGGERED! 
                        # Stop the speaker immediately.
                        self.speaker.stop()
                        self.is_speaking = False
                        
                    # Play a little ping sound safely!
                    try:
                        import winsound
                        winsound.Beep(700, 200)
                    except Exception:
                        pass
                        
                    # Automatically trigger the online listening phase!
                    self.interaction_complete_event.clear()
                    self.after(0, self.start_voice_input)
                    
                    # Wait securely for the entire interaction to finish without polling Tkinter
                    self.interaction_complete_event.wait()
                else:
                    time.sleep(0.1)
            except Exception as e:
                print(f"[System] Wake word critical error: {e}")
                time.sleep(2) # Backoff to prevent CPU spin

    def start_voice_input(self):
        if getattr(self, 'is_speaking', False):
            # Prevent manual click during speech to avoid mic conflicts with the active wake-word engine.
            # Use voice barge-in ("Pippo!") to interrupt instead.
            return
            
        current_text = self.mic_btn.cget("text")
        if current_text in ["LISTENING...", "THINKING..."]:
            return
            
        self.mic_btn.configure(text="LISTENING...", text_color="#ef4444", border_color="#ef4444")
        self.update_idletasks()
        threading.Thread(target=self._voice_thread, daemon=True).start()
        
    def _voice_thread(self):
        text = self.listener.listen()
        if text:
            self.after(0, self._handle_user_input, text)
        else:
            self.after(0, self._reset_mic_button)

    def _reset_mic_button(self, trigger_event=True):
        self.mic_btn.configure(text="🎙 SPEAK", text_color=self.primary, border_color=self.primary)
        if trigger_event:
            self.interaction_complete_event.set()

    def _handle_user_input(self, text):
        # Update UI without triggering the wake word event
        self._reset_mic_button(trigger_event=False)
        
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", f"\nYOU: {text}\n\n", "usr")
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")
        
        self.mic_btn.configure(text="THINKING...", text_color="#f59e0b", border_color="#f59e0b")
        self.update_idletasks()
        
        threading.Thread(target=self._process_ai, args=(text,), daemon=True).start()

    def _process_ai(self, text):
        self.after(0, self._append_ai_prefix)
        full_text = ""
        for chunk in self.agent.process_message_stream(text):
            full_text += chunk
            self.after(0, self._stream_chunk, chunk)
            
        self.after(0, self._finalize_ai_response)
        
        # Unblock wake word loop just before speaking, so it can actively listen for barge-ins!
        self.interaction_complete_event.set()
        
        # Speak the final text
        self.is_speaking = True
        self.speaker.speak(full_text) 
        self.is_speaking = False

    def _append_ai_prefix(self):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", f"> PIPPO: ")
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _stream_chunk(self, chunk):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", chunk)
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _finalize_ai_response(self):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", "\n")
        self.chat_box.configure(state="disabled")
        self._reset_mic_button(trigger_event=False)

def start_desktop(agent):
    app = NovaDesktopApp(agent)
    app.mainloop()
