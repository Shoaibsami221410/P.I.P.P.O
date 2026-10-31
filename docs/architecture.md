# NOVA AI Pet Architecture

The NOVA system is designed as a collection of independent AI/ML modules rather than a monolithic application. The physical robot is a future interface to this system.

## High-Level System Architecture

```text
                    NOVA AI PET
                         |
       +-----------------+------------------+
       |                 |                  |
       v                 v                  v
   AI BRAIN           VISION             MEMORY
       |                 |                  |
       |          +------+-------+          |
       |          |      |       |          |
       |          v      v       v          |
       |        Face   Emotion  Behavior    |
       |        ID      Model     Model     |
       |                                      
       +----------------+------------------+
                        |
                        v
                 CONTEXT ENGINE
                        |
                        v
                  AGENT / LLM
                        |
                 +------+------+
                 |             |
                 v             v
               TOOLS       RESPONSE
                 |             |
                 v             v
              YouTube       Text
              Search        Voice
              Timer
              etc.
```

## Core Modules

### 1. Vision Pipeline (`app/vision/` & `ml/`)
Handles all computer vision tasks. Will use CPU-friendly lightweight models (e.g., MobileNet, EfficientNet-lite) to accommodate hardware constraints.
- Face Detection & Recognition
- Facial Expression Classification (Custom ML)
- Behavior/Action Classification (Custom ML)

### 2. Context Engine (`app/context/`)
Combines multiple signals (Identity, Expression, Behavior, Text, Time) into a unified state, utilizing uncertainty rather than absolute claims (e.g., "User may be tired" vs "User is sad").

### 3. AI Brain & Agent (`app/agents/`)
The decision-making center powered by an LLM abstraction layer (`app/conversation/chat.py`). It relies on a configured personality and routes intents to appropriate tools.

### 4. Memory System (`app/memory/`)
Uses SQLite to store:
- Short-term memory
- Long-term memory
- Episodic memory
- Task memory

### 5. Skill/Tool System (`app/skills/`)
A modular system allowing the AI to act (e.g., YouTube search, Web search, Timers). Emphasizes security by explicitly defining allowed actions.

### 6. Hardware Interface (`app/hardware/`)
Abstracts physical interactions. Initially uses `MockHardware` on the laptop, paving the way for future `RaspberryPiHardware` or `JetsonHardware` integration.
