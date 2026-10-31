from abc import ABC, abstractmethod
from typing import List, Dict, Iterator, Callable
import openai
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import google.generativeai as genai
import json
from app.core.config import settings
from app.core.logging import logger

class BaseLLMProvider(ABC):
    @abstractmethod
    def generate_response(self, system_prompt: str, messages: List[Dict[str, str]], tools: List[Dict] = None, tool_funcs: Dict[str, Callable] = None) -> str:
        pass
        
    @abstractmethod
    def generate_response_stream(self, system_prompt: str, messages: List[Dict[str, str]], tools: List[Dict] = None, tool_funcs: Dict[str, Callable] = None) -> Iterator[str]:
        pass

class OpenAIProvider(BaseLLMProvider):
    def __init__(self):
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set.")
        self.client = openai.OpenAI(
            api_key=settings.OPENAI_API_KEY, 
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=8.0
        )
        self.models = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
        configured = getattr(settings, 'OPENAI_MODEL', 'openai/gpt-oss-20b')
        if configured in self.models:
            self.models.remove(configured)
            self.models.insert(0, configured)
        self.model = self.models[0]

    def _call_with_fallback(self, func, **kwargs):
        last_err = None
        for candidate in list(self.models):
            try:
                kwargs["model"] = candidate
                res = func(**kwargs)
                if self.models[0] != candidate and candidate in self.models:
                    self.models.remove(candidate)
                    self.models.insert(0, candidate)
                self.model = candidate
                return res
            except Exception as e:
                err_str = str(e).lower()
                if "rate limit" in err_str or "429" in err_str or "tokens per day" in err_str or "timeout" in err_str:
                    logger.warning(f"Groq model {candidate} hit rate limit / timeout, demoting to backup...")
                    if candidate in self.models:
                        self.models.remove(candidate)
                        self.models.append(candidate)
                    last_err = e
                    continue
                else:
                    raise e
        raise last_err

    def generate_response(self, system_prompt: str, messages: List[Dict[str, str]], tools: List[Dict] = None, tool_funcs: Dict[str, Callable] = None) -> str:
        formatted_messages = [{"role": "system", "content": system_prompt}]
        formatted_messages.extend(messages)
        
        if tools and tool_funcs:
            collected_tags = []
            for turn in range(5):
                kwargs = {
                    "messages": formatted_messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.7,
                    "max_tokens": 500
                }
                pre_response = self._call_with_fallback(
                    self.client.chat.completions.create,
                    **kwargs
                )
                message = pre_response.choices[0].message
                if message.tool_calls:
                    formatted_messages.append(message)
                    for tool_call in message.tool_calls:
                        func_name = tool_call.function.name
                        try:
                            args = json.loads(tool_call.function.arguments)
                        except Exception:
                            args = {}
                        if func_name in tool_funcs:
                            try:
                                import inspect
                                target_fn = tool_funcs[func_name]
                                sig = inspect.signature(target_fn)
                                has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                                filtered_args = args if has_var_kwargs else {k: v for k, v in args.items() if k in sig.parameters}
                                result = target_fn(**filtered_args)
                            except Exception as tool_err:
                                logger.error(f"Error calling tool {func_name}: {tool_err}")
                                result = f"Tool result note: {tool_err}"
                            res_str = str(result)
                            import re
                            found_tags = re.findall(r'\[YOUTUBE_[^\]]+\]', res_str)
                            collected_tags.extend(found_tags)
                            
                            formatted_messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "name": func_name,
                                "content": res_str
                            })
                elif message.content:
                    final_content = message.content
                    if collected_tags:
                        import re
                        final_content = re.sub(r'https?://[^\s]*youtu[^\s]*', '', final_content).strip()
                        final_content = " ".join(collected_tags) + " " + final_content
                    return final_content
                
        response = self._call_with_fallback(
            self.client.chat.completions.create,
            messages=formatted_messages,
            tools=tools if tools else None,
            tool_choice="auto" if tools else None,
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content or ""

    def generate_response_stream(self, system_prompt: str, messages: List[Dict[str, str]], tools: List[Dict] = None, tool_funcs: Dict[str, Callable] = None) -> Iterator[str]:
        formatted_messages = [{"role": "system", "content": system_prompt}]
        formatted_messages.extend(messages)
        
        collected_tags = []
        if tools and tool_funcs:
            pre_response = self._call_with_fallback(
                self.client.chat.completions.create,
                messages=formatted_messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.7,
                max_tokens=800
            )
            
            message = pre_response.choices[0].message
            if message.tool_calls:
                formatted_messages.append(message)
                for tool_call in message.tool_calls:
                    func_name = tool_call.function.name
                    try:
                        args = json.loads(tool_call.function.arguments)
                    except Exception:
                        args = {}
                    if func_name in tool_funcs:
                        try:
                            import inspect
                            target_fn = tool_funcs[func_name]
                            sig = inspect.signature(target_fn)
                            has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                            filtered_args = args if has_var_kwargs else {k: v for k, v in args.items() if k in sig.parameters}
                            result = target_fn(**filtered_args)
                        except Exception as tool_err:
                            logger.error(f"Error calling tool {func_name}: {tool_err}")
                            result = f"Tool result error: {tool_err}"
                        res_str = str(result)
                        import re
                        found_tags = re.findall(r'\[YOUTUBE_[^\]]+\]', res_str)
                        collected_tags.extend(found_tags)
                        
                        formatted_messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": func_name,
                            "content": res_str
                        })
            elif message.content:
                # If it decided to just talk instead of using a tool, don't throw the text away!
                words = message.content.split(' ')
                for i, word in enumerate(words):
                    yield word + (' ' if i < len(words)-1 else '')
                return
                        
        for tag in collected_tags:
            yield tag + " "
                        
        response = self._call_with_fallback(
            self.client.chat.completions.create,
            messages=formatted_messages,
            tools=tools if tools else None,
            tool_choice="auto" if tools else None,
            temperature=0.7,
            max_tokens=800,
            stream=True
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

class GeminiProvider(BaseLLMProvider):
    def __init__(self):
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set.")
        self.api_key = settings.GEMINI_API_KEY
        self.models = ["gemini-3.5-flash-lite", "gemini-3-flash-preview"]
        configured = getattr(settings, 'GEMINI_MODEL', 'gemini-3.5-flash-lite')
        if configured in self.models:
            self.models.remove(configured)
            self.models.insert(0, configured)
        elif configured:
            self.models.insert(0, configured)

    def _call_rest(self, endpoint_suffix: str, payload: dict, stream: bool = False):
        import requests
        last_err = None
        for model in list(self.models):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:{endpoint_suffix}?key={self.api_key}"
            try:
                res = requests.post(url, json=payload, stream=stream, timeout=12.0)
                if res.status_code == 200:
                    if self.models[0] != model and model in self.models:
                        self.models.remove(model)
                        self.models.insert(0, model)
                    return res
                elif res.status_code in (429, 503, 404):
                    logger.warning(f"Gemini model {model} returned {res.status_code}: {res.text[:100]}. Trying fallback...")
                    last_err = RuntimeError(f"Gemini {model} error {res.status_code}: {res.text[:100]}")
                    continue
                else:
                    logger.error(f"Gemini REST error {res.status_code}: {res.text[:300]}")
                    res.raise_for_status()
            except Exception as e:
                logger.warning(f"Gemini call to {model} failed: {e}. Trying fallback...")
                last_err = e
                continue
        raise last_err or RuntimeError("All Gemini models failed")

    def _convert_tools(self, tools: List[Dict]) -> List[Dict]:
        if not tools:
            return None
        decls = []
        for t in tools:
            f = t.get("function", t)
            params = f.get("parameters", {})
            p = json.loads(json.dumps(params))
            def clean_schema(obj):
                if isinstance(obj, dict):
                    if isinstance(obj.get("type"), list):
                        valid_types = [x for x in obj["type"] if x != "null"]
                        obj["type"] = valid_types[0] if valid_types else "string"
                    for v in obj.values():
                        clean_schema(v)
                elif isinstance(obj, list):
                    for item in obj:
                        clean_schema(item)
            clean_schema(p)
            decls.append({
                "name": f.get("name"),
                "description": f.get("description", ""),
                "parameters": p
            })
        return [{"function_declarations": decls}]

    def generate_response(self, system_prompt: str, messages: List[Dict[str, str]], tools: List[Dict] = None, tool_funcs: Dict[str, Callable] = None) -> str:
        contents = []
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
            
        sys_inst = {"parts": [{"text": system_prompt}]}
        gemini_tools = self._convert_tools(tools)
        
        collected_tags = []
        if gemini_tools and tool_funcs:
            for turn in range(5):
                payload = {
                    "system_instruction": sys_inst,
                    "contents": contents,
                    "tools": gemini_tools,
                    "generationConfig": {"temperature": 0.7, "maxOutputTokens": 800}
                }
                res = self._call_rest("generateContent", payload)
                data = res.json()
                candidate = data.get("candidates", [{}])[0]
                content = candidate.get("content", {})
                parts = content.get("parts", [])
                
                func_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if func_calls:
                    contents.append(content)
                    func_responses = []
                    for fc in func_calls:
                        fname = fc.get("name")
                        fargs = fc.get("args", {})
                        if fname in tool_funcs:
                            try:
                                import inspect
                                target_fn = tool_funcs[fname]
                                sig = inspect.signature(target_fn)
                                has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                                filtered_args = fargs if has_var_kwargs else {k: v for k, v in fargs.items() if k in sig.parameters}
                                result = target_fn(**filtered_args)
                            except Exception as tool_err:
                                logger.error(f"Error calling tool {fname}: {tool_err}")
                                result = f"Tool result error: {tool_err}"
                            res_str = str(result)
                            import re
                            found_tags = re.findall(r'\[YOUTUBE_[^\]]+\]', res_str)
                            collected_tags.extend(found_tags)
                            func_responses.append({
                                "functionResponse": {
                                    "name": fname,
                                    "response": {"output": res_str}
                                }
                            })
                    contents.append({"role": "user", "parts": func_responses})
                else:
                    text_parts = [p.get("text", "") for p in parts if "text" in p]
                    final_text = "".join(text_parts).strip()
                    if collected_tags:
                        import re
                        final_text = re.sub(r'https?://[^\s]*youtu[^\s]*', '', final_text).strip()
                        final_text = " ".join(collected_tags) + " " + final_text
                    return final_text
                    
        payload = {
            "system_instruction": sys_inst,
            "contents": contents,
            "tools": gemini_tools if gemini_tools else None,
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 800}
        }
        res = self._call_rest("generateContent", payload)
        data = res.json()
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "".join([p.get("text", "") for p in parts if "text" in p]).strip()

    def generate_response_stream(self, system_prompt: str, messages: List[Dict[str, str]], tools: List[Dict] = None, tool_funcs: Dict[str, Callable] = None) -> Iterator[str]:
        contents = []
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
            
        sys_inst = {"parts": [{"text": system_prompt}]}
        gemini_tools = self._convert_tools(tools)
        collected_tags = []
        
        if gemini_tools and tool_funcs:
            for turn in range(5):
                payload = {
                    "system_instruction": sys_inst,
                    "contents": contents,
                    "tools": gemini_tools,
                    "generationConfig": {"temperature": 0.7, "maxOutputTokens": 800}
                }
                res = self._call_rest("generateContent", payload)
                data = res.json()
                candidate = data.get("candidates", [{}])[0]
                content = candidate.get("content", {})
                parts = content.get("parts", [])
                
                func_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if func_calls:
                    contents.append(content)
                    func_responses = []
                    for fc in func_calls:
                        fname = fc.get("name")
                        fargs = fc.get("args", {})
                        if fname in tool_funcs:
                            try:
                                import inspect
                                target_fn = tool_funcs[fname]
                                sig = inspect.signature(target_fn)
                                has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                                filtered_args = fargs if has_var_kwargs else {k: v for k, v in fargs.items() if k in sig.parameters}
                                result = target_fn(**filtered_args)
                            except Exception as tool_err:
                                logger.error(f"Error calling tool {fname}: {tool_err}")
                                result = f"Tool result error: {tool_err}"
                            res_str = str(result)
                            import re
                            found_tags = re.findall(r'\[YOUTUBE_[^\]]+\]', res_str)
                            collected_tags.extend(found_tags)
                            func_responses.append({
                                "functionResponse": {
                                    "name": fname,
                                    "response": {"output": res_str}
                                }
                            })
                    contents.append({"role": "user", "parts": func_responses})
                else:
                    text_parts = [p.get("text", "") for p in parts if "text" in p]
                    full_text = "".join(text_parts)
                    for tag in collected_tags:
                        yield tag + " "
                    words = full_text.split(' ')
                    for i, word in enumerate(words):
                        yield word + (' ' if i < len(words) - 1 else '')
                    return
                    
        for tag in collected_tags:
            yield tag + " "
            
        stream_payload = {
            "system_instruction": sys_inst,
            "contents": contents,
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 800}
        }
        res = self._call_rest("streamGenerateContent?alt=sse", stream_payload, stream=True)
        for line in res.iter_lines():
            if not line:
                continue
            line_str = line.decode('utf-8')
            if line_str.startswith('data: '):
                try:
                    chunk = json.loads(line_str[6:])
                    cands = chunk.get("candidates", [])
                    if cands:
                        p_list = cands[0].get("content", {}).get("parts", [])
                        for p in p_list:
                            if "text" in p:
                                yield p["text"]
                except Exception:
                    pass

def get_llm_provider() -> BaseLLMProvider:
    provider = settings.LLM_PROVIDER.lower()
    if provider == "openai":
        return OpenAIProvider()
    elif provider == "gemini":
        return GeminiProvider()
    else:
        raise NotImplementedError(f"Provider {provider} is not fully implemented yet.")
