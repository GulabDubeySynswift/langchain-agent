# my_app/tools/search_tool.py
from typing import Literal
from langchain_core.tools import tool

@tool
def check_weather(city: str) -> Literal['Sunny', 'Rainy', 'Cloudy']:
    """
    Use this tool to check the current weather in a given city.
    The output is a string literal: 'Sunny', 'Rainy', or 'Cloudy'.
    """
    city = city.lower()
    if "tokyo" in city or "london" in city:
        return "Rainy"
    elif "dubai" in city or "miami" in city:
        return "Sunny"
    else:
        return "Cloudy"

# List of all tools available to the agent
AVAILABLE_TOOLS = [check_weather]