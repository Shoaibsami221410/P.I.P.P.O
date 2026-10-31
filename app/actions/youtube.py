import urllib.parse
import urllib.request
import re
import webbrowser
from app.core.logging import logger

def play_youtube_video(query: str) -> str:
    try:
        clean_query = query.replace("গান", "").replace("song", "").strip() or query
        encoded_query = urllib.parse.quote(clean_query)
        search_url = f"https://www.youtube.com/results?search_query={encoded_query}"
        
        req = urllib.request.Request(
            search_url, 
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
        )
        with urllib.request.urlopen(req, timeout=6) as response:
            html = response.read().decode('utf-8', errors='ignore')
            video_ids = re.findall(r"watch\?v=(\S{11})", html)
        
        if video_ids:
            video_id = video_ids[0]
            logger.info(f"Playing YouTube video for: {query} -> video_id: {video_id}")
            return f"[YOUTUBE_PLAY:{video_id}] আমি গানটি বাজাচ্ছি!"
        else:
            return f"[YOUTUBE_SEARCH:{encoded_query}] আমি গানটি অনুসন্ধান করেছি।"
    except Exception as e:
        logger.error(f"Failed to search YouTube: {e}")
        encoded_query = urllib.parse.quote(query)
        return f"[YOUTUBE_SEARCH:{encoded_query}] গানটি চালু করা হচ্ছে।"
