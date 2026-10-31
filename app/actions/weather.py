import os
import requests
from dotenv import load_dotenv

load_dotenv()

def get_user_location() -> str:
    """Traces the user's current city based on their internet connection/device."""
    try:
        # Using ipinfo.io because it is vastly more accurate in Bangladesh than ip-api
        res = requests.get("https://ipinfo.io/json", timeout=2)
        if res.status_code == 200:
            return res.json().get("city", "Dhaka")
    except:
        pass
    return "Dhaka"

def extract_city(user_message: str) -> str:
    """Attempts to extract a city name from the message. If none, traces IP."""
    msg = user_message.lower()
    
    # Simple heuristic to grab the word after 'in', 'of', or 'for'
    words = user_message.split()
    for i, w in enumerate(words):
        if w.lower() in ["in", "of", "for", "at"] and i + 1 < len(words):
            # Try to grab up to two words (e.g. "New York")
            if i + 2 < len(words) and words[i+1].istitle() and words[i+2].istitle():
                return f"{words[i+1]} {words[i+2]}"
            return words[i+1].strip("?.!,")
            
    # If no city is explicitly mentioned, return the traced location!
    return get_user_location()

def get_weather(city: str = None) -> str:
    if not city:
        city = get_user_location()
        
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "Error: OPENWEATHER_API_KEY is not set."
        
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            temp = data['main']['temp']
            desc = data['weather'][0]['description']
            return f"The current weather in {city} is {temp} degrees Celsius with {desc}."
        else:
            return f"Failed to get weather data for {city}."
    except Exception as e:
        return f"Weather API error: {e}"
