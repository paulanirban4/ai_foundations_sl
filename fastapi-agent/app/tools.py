import os

import requests
from langchain.tools import tool
from langchain_community.utilities import SerpAPIWrapper


@tool
def search_tool(query: str) -> str:
    """Search Google via SerpAPI for current events and external web knowledge."""
    if not os.getenv("SERPAPI_API_KEY"):
        return "SERPAPI_API_KEY is missing."
    return SerpAPIWrapper().run(query)


@tool
def weather_tool(location: str) -> str:
    """Get current weather, temperature, humidity, and wind for a location."""
    key = os.getenv("OPENWEATHER_API_KEY")
    if not key:
        return "OPENWEATHER_API_KEY is missing."
    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": location, "appid": key, "units": "metric"},
            timeout=20,
        )
    except requests.RequestException:
        return "Could not reach OpenWeatherMap."
    if not response.ok:
        return f"Weather API error: {response.status_code}"

    data = response.json()
    main = data["main"]
    return (
        f"Current weather in {data['name']}, {data['sys']['country']}:\n"
        f"- Condition: {data['weather'][0]['description']}\n"
        f"- Temperature: {main['temp']}°C\n"
        f"- Feels like: {main['feels_like']}°C\n"
        f"- Humidity: {main['humidity']}%\n"
        f"- Wind speed: {data['wind']['speed']} m/s"
    )
