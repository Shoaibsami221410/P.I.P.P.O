import sys
import os
import subprocess

# Auto-detect project venv and re-launch with venv python if run from global python
project_root = os.path.dirname(os.path.abspath(__file__))
venv_python = os.path.join(project_root, "venv", "Scripts", "python.exe")
if os.path.exists(venv_python):
    current_python = os.path.normcase(os.path.abspath(sys.executable))
    target_python = os.path.normcase(os.path.abspath(venv_python))
    if current_python != target_python:
        result = subprocess.run([venv_python] + sys.argv, cwd=project_root)
        sys.exit(result.returncode)

import argparse
from app.ui.cli import start_cli
def main():
    parser = argparse.ArgumentParser(description="NOVA AI Pet")
    parser.add_argument("--cli", action="store_true", help="Start in CLI mode")
    parser.add_argument("--pippo", action="store_true", help="Start Pippo in CLI mode")
    parser.add_argument("--gui", action="store_true", help="Start the Graphical Desktop Interface")
    parser.add_argument("--web", action="store_true", help="Start the Web API server")
    
    # Parse known args so we don't crash if other args exist
    args, unknown = parser.parse_known_args()

    if args.web:
        from app.api.server import start_server
        start_server()
    elif args.gui:
        from app.agents.agent import NovaAgent
        agent = NovaAgent()
        from app.ui.desktop import start_desktop
        start_desktop(agent)
    else:
        start_cli()

if __name__ == "__main__":
    main()
