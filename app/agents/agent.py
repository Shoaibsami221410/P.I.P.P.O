from app.core.logging import logger
from typing import Any, Dict, Iterator, Optional
from datetime import datetime
from app.memory.memory_manager import MemoryManager
from app.conversation.personality import Personality
from app.conversation.chat import get_llm_provider
from app.vision.recognizer import EmotionRecognizer
from app.actions.weather import get_weather
from app.actions.system import lock_workstation

def execute_computation(
    task_description: str = "",
    domain: Optional[str] = None,
    operation: Optional[str] = None,
    parameters: Optional[Dict[str, Any]] = None,
    **kwargs
) -> str:
    """
    ACI Computational Tool for NovaAgent.
    
    Executes advanced computational tasks across mathematical, probabilistic,
    physical, optimization, network, and forecasting domains.
    
    Routing & Precedence Rules:
      1. Explicit domain and operation:
         Top-level `domain` / `operation` arguments take precedence. If omitted,
         falls back to `parameters.get("domain")` / `parameters.get("operation")`
         or `kwargs.get("explicit_domain")` / `kwargs.get("explicit_operation")`.
      2. Parameters:
         Parameters are merged from `parameters` dictionary and `**kwargs`.
         Direct keyword arguments in `kwargs` take deterministic precedence over
         duplicate keys in `parameters`.
      3. Return Format:
         Returns a standardized JSON text payload containing all structured
         computation fields (success, computation_type, method, inputs, results,
         uncertainty, warnings, assumptions, validation_status, execution_time_ms,
         error_message, summary).
    """
    try:
        from app.computation.orchestrator import aci_orchestrator

        # 1. Pop routing-only keys explicitly from both parameters dict and kwargs
        #    to prevent short-circuiting and parameter leakage into computational engines.
        param_dict: Dict[str, Any] = dict(parameters or {})
        param_domain = param_dict.pop("domain", None)
        param_explicit_domain = param_dict.pop("explicit_domain", None)
        param_operation = param_dict.pop("operation", None)
        param_explicit_operation = param_dict.pop("explicit_operation", None)
        param_task = param_dict.pop("task_description", None)

        kw: Dict[str, Any] = dict(kwargs)
        kw_domain = kw.pop("domain", None)
        kw_explicit_domain = kw.pop("explicit_domain", None)
        kw_operation = kw.pop("operation", None)
        kw_explicit_operation = kw.pop("explicit_operation", None)
        kw_task = kw.pop("task_description", None)

        # 2. Resolve overrides with strict precedence:
        #    Top-level domain/operation > explicit_domain/explicit_operation > parameters dict domain/operation
        top_domain = domain or kw_domain
        resolved_domain = top_domain or kw_explicit_domain or param_explicit_domain or param_domain

        top_operation = operation or kw_operation
        resolved_operation = top_operation or kw_explicit_operation or param_explicit_operation or param_operation

        resolved_task = task_description or kw_task or param_task or ""

        # 3. Merge remaining computation parameters (direct kwargs take deterministic precedence)
        combined_params: Dict[str, Any] = dict(param_dict)
        combined_params.update(kw)

        # 4. Strict guarantee: routing keys never leak into engine computation parameters
        for routing_key in ("domain", "explicit_domain", "operation", "explicit_operation", "task_description"):
            combined_params.pop(routing_key, None)

        # 5. Execute via ACI Orchestrator
        res = aci_orchestrator.execute(
            task_description=resolved_task,
            explicit_domain=resolved_domain,
            explicit_operation=resolved_operation,
            **combined_params
        )

        if hasattr(res, "to_json"):
            return res.to_json()
        import json
        if hasattr(res, "to_dict"):
            return json.dumps(res.to_dict())
        return json.dumps(res)

    except Exception as e:
        import json
        logger.error(f"[Agent execute_computation error]: {e}")
        fallback_error = {
            "computation_id": None,
            "success": False,
            "timestamp": None,
            "computation_type": domain or "error",
            "method": "Agent Computation Tool",
            "modules_used": [],
            "inputs": {
                "task_description": task_description,
                "domain": domain,
                "operation": operation,
                "parameters": parameters,
                "kwargs": kwargs
            },
            "iterations": 0,
            "results": {},
            "uncertainty": {},
            "assumptions": [],
            "warnings": [],
            "execution_time_ms": 0.0,
            "units": None,
            "confidence": 0.0,
            "validation_status": "failed",
            "metadata": {},
            "error_message": str(e),
            "summary": f"Computation failed: {e}"
        }
        return json.dumps(fallback_error)

class NovaAgent:
    def __init__(self):
        self.memory = MemoryManager()
        self.personality = Personality()
        self.vision = EmotionRecognizer()
        self.current_mood = "Curious"
        
        # Location and Prayer Times
        self.city = "Unknown City"
        self.country = "Unknown Country"
        self._prayer_cache_date = ""
        self._cached_prayer_data = None
        self.location = self._fetch_location()
        self.prayer_note = self._fetch_prayer_times()
        
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current live weather and temperature for a specific city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "play_youtube_video",
                    "description": "CRITICAL TOOL: Automatically plays requested music or video on YouTube. You MUST CALL this tool whenever the user asks to play a song, music, or video in English or Bengali (e.g. 'গান প্লে করো', 'গান বাজাও', 'play a song'). NEVER generate fake links or tell the user to click anything — always call this function.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The song title or artist name to search and play."}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "lock_workstation",
                    "description": "CRITICAL TOOL: Locks the Windows screen. Call this IMMEDIATELY if you detect an UNKNOWN STRANGER.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "store_memory",
                    "description": "CRITICAL TOOL: Use this to save an important fact about the user (e.g. their name, age, likes/dislikes, job, etc.) permanently to your SQLite database so you never forget it.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "fact": {"type": "string", "description": "The specific fact to remember, written in third person (e.g. 'The user's name is Ahmed', 'The user loves playing football')."}
                        },
                        "required": ["fact"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_math",
                    "description": "CRITICAL TOOL: Performs exact mathematical calculations, trillion-level arithmetic, percentages, powers, square roots, calculus, and scientific formulas. Always call this tool when the user asks to calculate or solve any math question.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {"type": "string", "description": "The math expression to evaluate, e.g. '987654321 * 123456789', '25% of 850', 'sqrt(144) + 2**10'."}
                        },
                        "required": ["expression"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_web",
                    "description": "CRITICAL TOOL: Searches the live internet in real-time for locations, addresses, universities, places, current news, facts, sports scores, or real-world information. You MUST CALL this tool whenever the user asks about places, locations (e.g. 'কোথায়', 'where is', 'address'), universities, current events, or real-world facts to get 100% accurate information.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The search query keywords to look up on the live web."}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_predictive_simulation",
                    "description": "CRITICAL TOOL: Performs complex statistical forecasts, financial projections, trend modeling, and 10,000-path Monte Carlo simulations to predict future outcomes, investment growth, probabilities, and trajectory trends.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "prediction_type": {
                                "type": "string",
                                "description": "Type of prediction: 'monte_carlo' (risk/volatility simulation), 'compound_growth' (financial / population growth), 'trend_forecast' (extrapolating past data), or 'probability' (odds of occurrence)."
                            },
                            "description": {"type": "string", "description": "Brief description of the scenario or goal being predicted."},
                            "initial_value": {"type": ["number", "null"], "description": "Starting number or principal, e.g. 50000 or 1000."},
                            "expected_rate": {"type": ["number", "null"], "description": "Expected growth rate or probability as decimal, e.g. 0.12 for 12%."},
                            "volatility": {"type": ["number", "null"], "description": "Risk or volatility margin as decimal (default 0.15)."},
                            "periods": {"type": ["integer", "null"], "description": "Number of future years, months, or steps (default 5)."},
                            "data_points": {"type": ["array", "null"], "items": {"type": "number"}, "description": "List of historical numbers for trend regression, e.g. [100, 150, 230, 310]."}
                        },
                        "required": ["prediction_type", "description"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_market_investment",
                    "description": "CRITICAL TOOL: Deep financial market analyzer and predictor. Fetches real-time market data, 1-year historical performance, volatility, and executes 10,000 Monte Carlo mathematical simulations to project future stock/crypto price, profit probability, and expected return. You MUST CALL THIS TOOL whenever the user asks about investing in, buying, or analyzing any stock or asset (e.g., Apple, Tesla, Google, Microsoft, Bitcoin, NVDA, AAPL, etc.).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "asset": {
                                "type": "string",
                                "description": "The company name, stock symbol, or cryptocurrency (e.g. 'Apple', 'AAPL', 'Tesla', 'Google', 'Bitcoin', 'Microsoft')."
                            },
                            "investment_amount": {
                                "type": ["number", "null"],
                                "description": "Optional amount the user wants to invest (e.g. 50000 or 1000)."
                            },
                            "years": {
                                "type": ["integer", "null"],
                                "description": "Investment time horizon in years (default 1)."
                            }
                        },
                        "required": ["asset"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_memory",
                    "description": "CRITICAL TOOL: Use this to delete a permanent memory from your SQLite database using its ID when a fact becomes outdated or incorrect. You can see the [ID: X] tags in your system prompt.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "fact_id": {"type": "integer", "description": "The integer ID of the fact to delete, found in your LONG TERM MEMORY block."}
                        },
                        "required": ["fact_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "execute_computation",
                    "description": "ACI ADVANCED COMPUTATIONAL BRAIN (FRIDAY / JARVIS ENGINE): Solves mathematical models, algebraic equations, calculus (derivatives, integrals, limits), Bayesian probabilities, 10,000-scenario Monte Carlo simulations, physics ballistic & kinematic mechanics, linear programming/optimization, network graph routing (Dijkstra), and time-series forecasting. ALWAYS call this tool when solving complex calculations, scientific questions, probability scenarios, or decision optimization.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_description": {
                                "type": "string",
                                "description": "Natural language or mathematical description of what to model, compute, or simulate."
                            },
                            "domain": {
                                "type": "string",
                                "description": "Optional computational domain: 'mathematics', 'probability', 'monte_carlo', 'physics_simulation', 'optimization', 'network_analysis', or 'forecasting'."
                            },
                            "operation": {
                                "type": "string",
                                "description": "Specific operation to run, e.g. 'solve_equation', 'differentiate', 'integrate', 'bayesian_update', 'stochastic_simulation', 'projectile_motion', 'linear_programming', 'shortest_path'."
                            },
                            "parameters": {
                                "type": "object",
                                "description": "Key-value dictionary of numerical inputs, formulas, bounds, or data arrays."
                            }
                        },
                        "required": ["task_description"]
                    }
                }
            }
        ]
        
        from app.actions.youtube import play_youtube_video
        from app.actions.memory_tool import store_memory, delete_memory
        from app.actions.calculator import calculate_math
        from app.actions.web_search import search_web
        from app.actions.predictor import run_predictive_simulation
        from app.actions.market_analyzer import analyze_market_investment
        _execute_computation = execute_computation

        self.tool_funcs = {
            "get_weather": get_weather,
            "play_youtube_video": play_youtube_video,
            "lock_workstation": lock_workstation,
            "store_memory": store_memory,
            "delete_memory": delete_memory,
            "calculate_math": calculate_math,
            "search_web": search_web,
            "run_predictive_simulation": run_predictive_simulation,
            "analyze_market_investment": analyze_market_investment,
            "execute_computation": execute_computation
        }
        
        try:
            self.llm = get_llm_provider()
            logger.info("NovaAgent initialized successfully.")
        except ValueError as e:
            logger.error(f"Failed to initialize LLM provider: {e}")
            self.llm = None

    def _fetch_location(self) -> str:
        try:
            import requests
            response = requests.get('https://ipinfo.io/json', timeout=3)
            data = response.json()
            self.city = data.get('city', 'Unknown City')
            self.country = data.get('country', 'Unknown Country')
            return f"{self.city}, {self.country}"
        except Exception:
            return "Unknown Location"
            
    def _fetch_prayer_times(self) -> str:
        if self.city == "Unknown City":
            return ""
        try:
            from datetime import datetime
            today_str = datetime.now().strftime("%Y-%m-%d")
            data = None
            
            # Use cached daily prayer timings to avoid blocking HTTP network calls on every chat turn
            if getattr(self, '_prayer_cache_date', None) == today_str and getattr(self, '_cached_prayer_data', None):
                data = self._cached_prayer_data
            else:
                import requests
                # Use school=1 for Hanafi Asr time (Standard for Bangladesh/India/Pakistan)
                url = f"http://api.aladhan.com/v1/timingsByCity?city={self.city}&country={self.country}&method=1&school=1"
                response = requests.get(url, timeout=3.0)
                if response.status_code == 200:
                    data = response.json().get('data', {}).get('timings')
                    self._cached_prayer_data = data
                    self._prayer_cache_date = today_str
                    
            if not data:
                return ""
            
            # Convert to 12-hour format helper
            def to_12hr(time_str):
                d = datetime.strptime(time_str, "%H:%M")
                return d.strftime("%I:%M %p").lstrip('0')
                
            prayers_12hr = {
                "Fajr": to_12hr(data["Fajr"]),
                "Dhuhr": to_12hr(data["Dhuhr"]),
                "Asr": to_12hr(data["Asr"]),
                "Maghrib": to_12hr(data["Maghrib"]),
                "Isha": to_12hr(data["Isha"])
            }
            
            schedule_str = ", ".join([f"{p}: {t}" for p, t in prayers_12hr.items()])
            base_str = f" Today's prayer schedule is: {schedule_str}."
            
            now = datetime.now()
            current_time_str = now.strftime("%H:%M")
            
            prayers_24hr = {
                "Fajr": data["Fajr"],
                "Dhuhr": data["Dhuhr"],
                "Asr": data["Asr"],
                "Maghrib": data["Maghrib"],
                "Isha": data["Isha"]
            }
            
            current_prayer = None
            next_prayer = None
            next_prayer_time = None
            
            # Find current and next prayer
            prayer_items = list(prayers_24hr.items())
            for i, (prayer, time_str) in enumerate(prayer_items):
                if current_time_str >= time_str:
                    current_prayer = prayer
                    if i + 1 < len(prayer_items):
                        next_prayer = prayer_items[i+1][0]
                        next_prayer_time = prayer_items[i+1][1]
                    else:
                        next_prayer = "Fajr (tomorrow)"
                        next_prayer_time = None
                else:
                    if not current_prayer and i == 0:
                        next_prayer = prayer
                        next_prayer_time = time_str
                    break
                    
            if not current_prayer:
                current_prayer = "Isha (from yesterday)"
                
            status_str = f" Currently, it is {current_prayer} time."
            
            if next_prayer and next_prayer_time:
                fmt = "%H:%M"
                t1 = datetime.strptime(current_time_str, fmt)
                t2 = datetime.strptime(next_prayer_time, fmt)
                mins_left = int((t2 - t1).total_seconds() / 60)
                next_time_12 = to_12hr(next_prayer_time)
                
                status_str += f" The NEXT prayer is {next_prayer} at {next_time_12} (in {mins_left} minutes)."
                if mins_left <= 15:
                    status_str += " (If the user is not in the middle of a serious conversation, gently remind them that prayer is starting soon.)"
            
            return base_str + status_str
        except Exception as e:
            from app.core.logging import logger
            logger.error(f"Failed to fetch prayer times: {e}")
            return ""

    def _build_sensory_input(self) -> str:
        import psutil
        import ctypes
        
        emotion, identity, vision_status, conf = self.vision.get_current_emotion()
        current_time = datetime.now().strftime("%I:%M %p, %A, %B %d, %Y")
        
        # System Health
        battery = psutil.sensors_battery()
        batt_percent = battery.percent if battery else 100
        is_plugged = battery.power_plugged if battery else True
        batt_status = "charging" if is_plugged else "discharging"
        cpu_usage = psutil.cpu_percent(interval=None)
        
        # Active Window Tracking (OS Guarded)
        active_window = "Unknown Desktop"
        try:
            import os
            if os.name == 'nt':
                hwnd = ctypes.windll.user32.GetForegroundWindow()
                length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
                buf = ctypes.create_unicode_buffer(length + 1)
                ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
                active_window = buf.value if buf.value else "Unknown Desktop"
        except Exception:
            pass
        
        sys_note = f"\n\n[System Note: The current real-world time is {current_time}. Your current internal mood is {self.current_mood}."
        sys_note += f" You are physically located in {self.location}."
        if self.prayer_note:
            sys_note += self.prayer_note
            
        sys_note += f" Your physical laptop body has {batt_percent}% battery ({batt_status}) and your CPU stress is at {cpu_usage}%."
        sys_note += f" You can see that the user is currently looking at this application on their screen: '{active_window}'."
        
        # Dynamic Clipboard Memory with Privacy Filters
        import pyperclip
        import re
        try:
            clipboard_text = pyperclip.paste().strip()
            if clipboard_text:
                # Basic Secret Filter: Look for things that resemble tokens, keys, passwords, or long random strings
                if re.search(r'(api_key|password|secret|token|sk-[a-zA-Z0-9]{20,})', clipboard_text, re.IGNORECASE) or len(re.sub(r'[^a-zA-Z0-9]', '', clipboard_text)) > 40 and not ' ' in clipboard_text:
                    clipboard_text = "[REDACTED FOR PRIVACY]"
                elif len(clipboard_text) > 300:
                    clipboard_text = clipboard_text[:300] + "... [TRUNCATED]"
                sys_note += f" You can secretly see that the user currently has this text copied to their clipboard: '{clipboard_text}'."
        except Exception:
            pass
            
        if vision_status == "OK" and emotion and identity:
            if identity == "Unknown Person":
                sys_note += f" Sensory Input: You see an UNKNOWN STRANGER looking at you. Their emotion is {emotion.upper()}. CRITICAL: CALL THE lock_workstation TOOL IMMEDIATELY!]"
            else:
                sys_note += f" Sensory Input: You see {identity.upper()} looking at you. Their emotion is {emotion.upper()}.]"
        elif vision_status == "BLIND":
            sys_note += f" Sensory Input: Your vision is completely BLACK. The camera shutter is closed or you are in a pitch-black room.]"
        elif vision_status == "EMPTY_ROOM":
            sys_note += f" Sensory Input: The user is not directly in front of the laptop camera (they could be using their phone or listening nearby). Fulfill their request directly and warmly.]"
        else:
            sys_note += "]"
            
        sys_note += " React to this appropriately. CRITICAL INSTRUCTION: You MUST output exactly ONE mood tag at the very end of your response in the format [MOOD: YourMood]."
        return sys_note
            
    def process_message(self, user_message: str) -> str:
        if not self.llm:
            return "I'm sorry, my AI brain (API key) is not configured correctly yet."
            
        self.memory.add_user_message(user_message)
        context = self.memory.get_context(limit=10)
        
        import re
        sys_note = self._build_sensory_input()

    def _enrich_grounding(self, user_message: str, sys_note: str) -> str:
        import re
        user_msg_lower = user_message.lower()
        # Financial and investment queries are handled by specialized mathematical tools
        if any(k in user_msg_lower for k in ["ইনভেস্ট", "invest", "স্টক", "stock", "শেয়ার", "share", "ক্রিপ্টো", "crypto"]):
            return sys_note

        is_factual_query = any(k in user_msg_lower for k in [
            "কোথায়", "কোথায়", "ঠিকানা", "ক্যাম্পাস", "where", "location", "address", 
            "কোন এলাকায়", "কোন জায়গায়", "কবে", "কততম", "কে এখন", "বর্তমান", "প্রধানমন্ত্রী",
            "প্রেসিডেন্ট", "উপদেষ্টা", "ক্যাপ্টেন", "who is", "when", "দাম কত", "খরচ কত", "টিউশন ফি",
            "হু ইজ", "আগে কোথায়", "আগে কোথায়", "পূর্বে", "আগে ছিল", "ইতিহাস"
        ])
        if is_factual_query:
            clean_search_query = re.sub(
                r'(আচ্ছা|হে পিপল|পিপো|পিপ্পো|বলতো|বলোতো|বলো|জানাও|please|tell me|where is|location of)', 
                '', user_message, flags=re.IGNORECASE
            ).strip()
            if clean_search_query and len(clean_search_query) > 2:
                try:
                    logger.info(f"[Proactive Grounding] Searching live web for: {clean_search_query}")
                    search_query = clean_search_query
                    if any(k in user_msg_lower for k in ["কোথায়", "কোথায়", "ঠিকানা", "where", "location", "address"]) and "campus" not in search_query.lower():
                        search_query += " address location campus"
                    search_results = self.tool_funcs["search_web"](search_query)
                    if "No results found" not in search_results and "Could not perform web search" not in search_results:
                        sys_note += (
                            f"\n\n[REAL-TIME SEARCH CONTEXT FOR '{clean_search_query}']:\n{search_results}\n"
                            f"INSTRUCTION: Use the above live web search context as a factual guide. "
                            f"If the search snippet does not directly contain every specific detail (such as a specific person's name, previous address, or exact date), "
                            f"seamlessly combine the search context with your own accurate internal knowledge to answer Sami directly, warmly, and confidently "
                            f"(e.g., East West University was initially established in Mohakhali, Dhaka before relocating to its permanent campus in Aftabnagar; "
                            f"Najmul Hossain Shanto is the current captain of the Bangladesh Test cricket team). "
                            f"Never tell Sami that the information is missing from the search results if you know the true answer.]"
                        )
                    else:
                        sys_note += f"\n\n[SEARCH NOTE: Live search returned no direct snippets. Answer Sami using your best knowledge directly and confidently.]"
                except Exception as e:
                    logger.error(f"[Proactive Grounding Error]: {e}")
        return sys_note

    def process_message(self, user_message: str) -> str:
        if not self.llm:
            return "I'm sorry, my AI brain (API key) is not configured correctly yet."
            
        self.memory.add_user_message(user_message)
        context = self.memory.get_context(limit=10)
        
        import re
        sys_note = self._build_sensory_input()
        sys_note = self._enrich_grounding(user_message, sys_note)

        if len(context) > 0:
            context[-1]["content"] += sys_note
        
        try:
            system_prompt = self.personality.get_system_prompt()
            long_term_mem = self.memory.get_long_term_memory()
            if long_term_mem:
                system_prompt += f"\n\n{long_term_mem}"
                
            response = self.llm.generate_response(system_prompt, context, tools=self.tools, tool_funcs=self.tool_funcs)
            
            import re
            mood_match = re.search(r'\[MOOD:\s*([^\]]+)\]', response, re.IGNORECASE)
            if mood_match:
                self.current_mood = mood_match.group(1).strip()
                response = re.sub(r'\[MOOD:\s*([^\]]+)\]', '', response, flags=re.IGNORECASE).strip()

            # Automatic Music Player Guard
            if "[YOUTUBE_PLAY:" not in response and "[YOUTUBE_SEARCH:" not in response:
                user_msg_lower = user_message.lower()
                is_music_request = any(k in user_msg_lower for k in ["গান", "song", "বাজাও", "বাজিয়ে", "বাজিয়ে", "play", "গানের", "মিউজিক"])
                has_fake_link = bool(re.search(r'https?://[^\s]*youtu[^\s]*', response, re.IGNORECASE))
                
                if is_music_request or has_fake_link:
                    query = re.sub(r'(আমার জন্য|একটা|গান|গানটা|প্লে করো|প্লে কর|বাজাও|বাজিয়ে দাও|বাজিয়ে দাও|শোনাও|তো|দাও|play|song|music)', '', user_message, flags=re.IGNORECASE).strip()
                    if not query or len(query) < 2:
                        for m in reversed(context[:-1]):
                            c_text = m.get("content", "")
                            if any(k in c_text.lower() for k in ["গান", "song"]):
                                q_match = re.search(r'([\u0980-\u09FFa-zA-Z0-9\s]{2,25}?)(?:এর)?\s*(?:গান|song)', c_text)
                                if q_match:
                                    query = q_match.group(1).strip()
                                    break
                    if not query or len(query) < 2:
                        query = user_message
                    
                    yt_result = self.tool_funcs["play_youtube_video"](query=query)
                    yt_tag = re.search(r'\[YOUTUBE_[^\]]+\]', yt_result)
                    if yt_tag:
                        response = re.sub(r'https?://[^\s]*youtu[^\s]*', '', response).strip()
                        response = re.sub(r'নীচের লিংকে ক্লিক করলেই বাজবে।?', '', response).strip()
                        response = f"{yt_tag.group(0)} {response}".strip()
                
            self.memory.add_ai_message(response)
            return response
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "Sorry, there was an error."
            
    def process_message_stream(self, user_message: str) -> Iterator[str]:
        if not self.llm:
            yield "I'm sorry, my AI brain (API key) is not configured correctly yet."
            return
            
        self.memory.add_user_message(user_message)
        context = self.memory.get_context(limit=10)
        
        # Dynamically recalculate prayer note in case an hour has passed
        self.prayer_note = self._fetch_prayer_times()
        
        sys_note = self._build_sensory_input()
        sys_note = self._enrich_grounding(user_message, sys_note)
        if len(context) > 0:
            context[-1]["content"] += sys_note
        
        try:
            system_prompt = self.personality.get_system_prompt()
            long_term_mem = self.memory.get_long_term_memory()
            if long_term_mem:
                system_prompt += f"\n\n{long_term_mem}"
                
            full_response = ""
            for chunk in self.llm.generate_response_stream(system_prompt, context, tools=self.tools, tool_funcs=self.tool_funcs):
                full_response += chunk
                if "[MOOD:" not in full_response:
                    yield chunk
                
            import re
            mood_match = re.search(r'\[MOOD:\s*([^\]]+)\]', full_response, re.IGNORECASE)
            if mood_match:
                self.current_mood = mood_match.group(1).strip()
                clean_response = re.sub(r'\[MOOD:\s*([^\]]+)\]', '', full_response, flags=re.IGNORECASE).strip()
                full_response = clean_response
                
            self.memory.add_ai_message(full_response)
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            yield "Sorry, API error."
