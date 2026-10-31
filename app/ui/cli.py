from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from app.agents.agent import NovaAgent
from app.audio.speaker import Speaker
from app.audio.listener import Listener
import sys

console = Console()

def print_header():
    header = """
[bold cyan]-----------------------------------------[/bold cyan]
[bold white]              NOVA AI PET                [/bold white]
[bold cyan]-----------------------------------------[/bold cyan]
[dim]Phase 1: Text-Based Interaction[/dim]
[dim]Type 'quit' or 'exit' to stop.[/dim]
[bold cyan]-----------------------------------------[/bold cyan]
"""
    console.print(header)

def start_cli():
    print_header()
    
    agent = NovaAgent()
    agent.memory.start_new_conversation()
    
    # Check if we are running in Voice Mode
    if "--pippo" in sys.argv or "--jarvis" in sys.argv:
        start_pippo_loop(agent)
    else:
        start_text_loop(agent)

def start_text_loop(agent):
    while True:
        try:
            user_input = Prompt.ask("\n[bold green]YOU[/bold green]")
            
            if user_input.strip().lower() in ['quit', 'exit']:
                console.print("[bold yellow]NOVA:[/bold yellow] Bye! See you later! 👋")
                break
            
            if not user_input.strip():
                continue
                
            console.print("\n[bold cyan]NOVA:[/bold cyan] ", end="")
            for chunk in agent.process_message_stream(user_input):
                print(chunk, end="", flush=True)
            print("\n")
            
        except KeyboardInterrupt:
            console.print("\n\n[bold yellow]NOVA:[/bold yellow] Bye! See you later! 👋")
            sys.exit(0)

def start_pippo_loop(agent):
    console.print("\n[bold cyan]*** PIPPO VOICE PROTOCOL INITIATED ***[/bold cyan]")
    
    try:
        speaker = Speaker()
        listener = Listener()
    except Exception as e:
        console.print(f"[bold red]Failed to initialize audio devices: {e}[/bold red]")
        sys.exit(1)
        
    speaker.speak("পিপ্পো অনলাইন। আমি প্রস্তুত।")
    
    while True:
        try:
            # 1. Listen for user voice
            user_input = listener.listen()
            
            if not user_input:
                continue # Timeout or didn't catch anything, just loop back
                
            console.print(f"\n[bold green]YOU (Voice):[/bold green] {user_input}")
            
            if user_input.strip().lower() in ['quit', 'exit', 'shut down', 'sleep']:
                console.print("[bold yellow]PIPPO:[/bold yellow] Powering down. Goodbye!")
                speaker.speak("বিদায়!")
                break
                
            console.print("\n[bold cyan]PIPPO:[/bold cyan] ", end="")
            
            # 2. Process text through LLM (we don't stream here because TTS needs full sentences)
            # We'll use the regular process_message instead of stream to get the full block for speech
            response = agent.process_message(user_input)
            console.print(response)
            
            # 3. Speak the response aloud
            speaker.speak(response)
            
        except KeyboardInterrupt:
            console.print("\n\n[bold yellow]PIPPO:[/bold yellow] System terminated.")
            sys.exit(0)
