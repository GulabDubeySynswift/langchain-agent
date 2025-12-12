# my_app/components/llm_setup.py
from langchain_anthropic import ChatAnthropic
from my_app.utils.config import CONFIG

# Use a powerful model like Claude 3 Sonnet
LLM = ChatAnthropic(
    api_key=CONFIG.ANTHROPIC_API_KEY,
    model_name = "claude-3-5-haiku-20241022",
    temperature=0
)