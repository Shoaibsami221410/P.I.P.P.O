import yaml
from pathlib import Path

class Personality:
    def __init__(self, config_path: str = "configs/personality.yaml"):
        self.config_path = Path(config_path)
        self.name = "NOVA"
        self.traits = []
        self.system_prompt = "You are a helpful AI."
        self.load()

    def load(self):
        if not self.config_path.exists():
            return
            
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            
        self.name = data.get("name", self.name)
        self.traits = data.get("traits", self.traits)
        
        # Construct the system prompt from background and rules
        prompt = data.get("background", "") + "\n\nRules:\n"
        for rule in data.get("rules", []):
            prompt += f"- {rule}\n"
            
        self.system_prompt = prompt
        
    def get_system_prompt(self) -> str:
        # We reload every time so changes are immediate
        self.load()
        return self.system_prompt
