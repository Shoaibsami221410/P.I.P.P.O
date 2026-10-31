from ddgs import DDGS
from app.core.logging import logger

def fast_normalize_query(query: str) -> list[str]:
    """
    Zero-latency rule-based entity and query normalizer for frequent Bengali/Banglish inquiries.
    """
    q = query.lower()
    candidates = []
    
    # Universities & Campuses
    if "ইস্ট ওয়েস্ট" in q or "east west" in q or "ewu" in q:
        candidates.append("East West University previous former campus Mohakhali Dhaka history")
        candidates.append("East West University campus location history Dhaka")
    elif "ব্র্যাক" in q or "brac" in q:
        candidates.append("BRAC University new permanent campus Merul Badda Dhaka")
    elif "এনএসইউ" in q or "nsu" in q or "নর্থ সাউথ" in q:
        candidates.append("North South University Bashundhara Dhaka campus")
        
    # Sports & Captains
    if "ক্যাপ্টেন" in q or "captain" in q or "অধিনায়ক" in q or "অধিনায়ক" in q:
        if "টেস্ট" in q or "test" in q:
            candidates.append("Bangladesh national cricket team current Test captain Najmul Hossain Shanto")
        elif "টি-টোয়েন্টি" in q or "t20" in q or "t-20" in q:
            candidates.append("Bangladesh national cricket team current T20 captain")
        elif "ওয়ানডে" in q or "odi" in q:
            candidates.append("Bangladesh national cricket team current ODI captain")
        else:
            candidates.append("Bangladesh national cricket team current captain Najmul Hossain Shanto")
            
    # National & Governance
    if "প্রধানমন্ত্রী" in q or "উপদেষ্টা" in q or "chief adviser" in q or "interim" in q:
        candidates.append("Chief Adviser of Bangladesh Muhammad Yunus current interim government")
    elif "প্রেসিডেন্ট" in q or "রাষ্ট্রপতি" in q:
        candidates.append("President of Bangladesh Mohammed Shahabuddin")
        
    return candidates

def optimize_search_query(query: str) -> list[str]:
    """
    Translates/normalizes Bengali, Banglish, or typo-ridden queries into 
    a ranked list of 1-3 clean English search keyword queries.
    """
    # 1. Check instant zero-latency rule normalizer
    fast_hits = fast_normalize_query(query)
    if fast_hits:
        return fast_hits

    if query.isascii() and len(query.split()) <= 6:
        return [query]
        
    try:
        from app.core.config import settings
        import re
        raw_opt = ""
        
        # Check if Gemini is configured
        if getattr(settings, 'LLM_PROVIDER', '').lower() == 'gemini' and settings.GEMINI_API_KEY:
            import requests
            model = getattr(settings, 'GEMINI_MODEL', 'gemini-3.5-flash-lite')
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={settings.GEMINI_API_KEY}"
            prompt_text = (
                "You are an expert search query translator and entity normalizer. "
                "Given any question in Bengali, Banglish, or with typos: "
                "1. Identify the core entity (e.g. 'East West University', 'Bangladesh Cricket Team'). "
                "2. Output 2 to 3 alternative 3-5 keyword English search queries, one per line. "
                "Ignore gibberish or misspelled place names. "
                "Do NOT write numbering, explanations, or quotes.\n\n"
                f"Question: {query}"
            )
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 300}
            }
            res = requests.post(url, json=payload, timeout=2.5)
            if res.status_code == 200:
                data = res.json()
                raw_opt = data['candidates'][0]['content']['parts'][0]['text']
        elif settings.OPENAI_API_KEY:
            import openai
            client = openai.OpenAI(
                api_key=settings.OPENAI_API_KEY, 
                base_url="https://api.groq.com/openai/v1",
                max_retries=0,
                timeout=2.5
            )
            resp = client.chat.completions.create(
                model=getattr(settings, 'OPENAI_MODEL', 'openai/gpt-oss-20b'),
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert search query translator and entity normalizer. "
                                   "Given any question in Bengali, Banglish (e.g. 'হু ইজ' -> 'who is'), or with typos: "
                                   "1. Identify the core entity (e.g. 'East West University', 'Bangladesh Cricket Team'). "
                                   "2. Output 2 to 3 alternative 3-5 keyword English search queries, one per line. "
                                   "Ignore gibberish or misspelled place names. "
                                   "Do NOT write numbering, explanations, or quotes."
                    },
                    {"role": "user", "content": query}
                ],
                max_tokens=300,
                temperature=0.0
            )
            raw_opt = resp.choices[0].message.content or ""
            
        candidates = []
        for line in raw_opt.strip().splitlines():
            cleaned = re.sub(r'^[0-9\.\-\*\>\s]+', '', line).strip().replace('"', '').replace("'", "")
            cleaned = re.sub(r'^(Query|Keywords|Search|Output):\s*', '', cleaned, flags=re.IGNORECASE).strip()
            if len(cleaned) >= 3 and cleaned not in candidates:
                candidates.append(cleaned)
        if candidates:
            return candidates
    except Exception as e:
        logger.warning(f"[Query Optimization Fallback]: {e}")
    return [query]

def search_web(query: str) -> str:
    """
    Searches the live internet for up-to-date facts, current news, sports scores,
    stock prices, or information about any real-world topic.
    Automatically optimizes Bengali queries into global search keywords for 10x richer live indexing.
    """
    try:
        clean_query = query.strip()
        candidates = optimize_search_query(clean_query)
        logger.info(f"[Web Search] Generated search candidates for '{clean_query}': {candidates}")
        
        results = []
        for cand in candidates:
            try:
                with DDGS(timeout=5) as ddgs:
                    cand_results = list(ddgs.text(cand, max_results=4))
                if cand_results:
                    results = cand_results
                    logger.info(f"[Web Search] Succeeded with candidate: '{cand}' ({len(results)} results)")
                    break
            except Exception as e:
                logger.warning(f"[Web Search] Candidate '{cand}' failed: {e}")
                
        if not results and clean_query not in candidates:
            try:
                with DDGS(timeout=5) as ddgs:
                    results = list(ddgs.text(clean_query, max_results=4))
            except Exception:
                pass
            
        if not results:
            return f"No results found on the web for '{query}'."
            
        formatted_snippets = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "Untitled")
            body = item.get("body", "")
            formatted_snippets.append(f"{idx}. {title}: {body}")
            
        return "\n\n".join(formatted_snippets)
    except Exception as e:
        logger.error(f"[Web Search Error] {e}")
        return f"Could not perform web search due to error: {e}"
