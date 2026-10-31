import asyncio
import edge_tts
import pygame
import os
import tempfile
import time

class Speaker:
    def __init__(self, voice="bn-BD-NabanitaNeural"):
        # bn-BD-NabanitaNeural is a high-quality Bengali female voice
        self.voice = voice
        # We must set the frequency to 48000 to match the MP3 file, otherwise the audio cracks!
        pygame.mixer.init(frequency=48000)

    async def _generate_audio(self, text, output_file):
        # Slightly increase rate and pitch for a more energetic, less robotic pace
        communicate = edge_tts.Communicate(text, self.voice, rate="+10%", pitch="+2Hz")
        await communicate.save(output_file)

    def stop(self):
        """Immediately halts audio playback for barge-in interruption."""
        self.is_interrupted = True
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()

    def speak(self, text):
        """
        Synchronously speaks the text by creating a temporary mp3 file and playing it.
        Can be interrupted by calling stop().
        """
        if not text.strip():
            return
            
        self.is_interrupted = False
        
        # Microsoft Edge-TTS Bug Fix: Nabanita sometimes reads the literal "." character in numbers 
        # using a highly inappropriate rural Bengali slang word for "dot". 
        # We must forcefully convert decimals to the word " point ".
        # Microsoft Edge-TTS Bug Fixes for Bengali Nabanita:
        import re
        
        # 1. Decimal bug: replace dots in numbers with " point "
        text = re.sub(r'(\d+)\.(\d+)', r'\1 point \2', text)
        
        # 2. Time bug: 10:30 is often misread as "10 ratio 30". Change to "10 ta 30"
        text = re.sub(r'(\d+):(\d+)', r'\1 ta \2', text)
        
        # 3. Number commas: 10,000 misread as "10 koma 000". Remove the comma.
        text = re.sub(r'(\d+),(\d+)', r'\1\2', text)
        
        # 4. Ranges: 10-20 misread as "10 biyog 20" (minus). Change to "theke" (to)
        text = re.sub(r'(\d+)-(\d+)', r'\1 theke \2', text)
        
        # 5. Math & Symbols
        text = text.replace("%", " percent")
        text = text.replace("+", " plus ")
        text = text.replace("=", " soman ")
            
        # We need an event loop to run edge_tts
        temp_file = os.path.join(tempfile.gettempdir(), "nova_speech.mp3")
        
        try:
            asyncio.run(self._generate_audio(text, temp_file))
            
            # Abort completely if a barge-in happened during the network call
            if self.is_interrupted:
                try:
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                except Exception:
                    pass
                return
                
            # Play the audio using pygame
            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()
            
            # Wait for it to finish playing or until interrupted
            while pygame.mixer.music.get_busy() and not self.is_interrupted:
                time.sleep(0.05)
                
            # Stop explicitly just in case
            if self.is_interrupted:
                pygame.mixer.music.stop()
                
            # Unload the file so we can overwrite it next time
            pygame.mixer.music.unload()
            
        except Exception as e:
            print(f"[Audio Error]: {e}")
