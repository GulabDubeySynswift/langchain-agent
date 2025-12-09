import os
import re
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint
from langchain.tools import tool

# Load environment variables (HF Token)
load_dotenv()

# Check for API Token - try multiple possible variable names
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN")

if not hf_token:
    raise ValueError(
        "Hugging Face API token not found. Please set one of these environment variables:\n"
        "  - HUGGINGFACEHUB_API_TOKEN\n"
        "  - HUGGINGFACE_API_KEY\n"
        "  - HF_TOKEN\n"
        "Get your token from: https://huggingface.co/settings/tokens"
    )

# 1. Setup Hugging Face LLM
# Use HuggingFace Inference API directly with a model that supports text-generation
# Try different models that are commonly available
model_options = [
    "gpt2",
    "distilgpt2", 
    "EleutherAI/gpt-neo-125M",
    "google/flan-t5-base"
]

llm = None
last_error = None
for model_id in model_options:
    try:
        llm = HuggingFaceEndpoint(
            repo_id=model_id,
            temperature=0.1,
            max_new_tokens=512,
            huggingfacehub_api_token=hf_token
        )
        print(f"Attempting to use model: {model_id}")
        # Just initialize, we'll test during actual use
        break
    except Exception as e:
        last_error = e
        print(f"Model {model_id} initialization failed, trying next...")
        continue

if llm is None:
    raise ValueError(
        f"Could not initialize any HuggingFace model. Last error: {last_error}\n"
        "Please check your API token and network connection. "
        "You may need to use a different model or check HuggingFace model availability."
    )

# 2. Define Tools using the @tool decorator
@tool
def calculator(expression: str) -> str:
    """Useful for when you need to answer questions about math."""
    try:
        # Use eval carefully, only for trusted input like basic math
        return str(eval(expression))
    except Exception as e:
        return f"Error evaluating expression: {e}"

@tool
def get_current_weather(city: str) -> str:
    """Returns the current weather for a specified city. Returns a simulated result."""
    if "boston" in city.lower():
        return "The weather in Boston is 15°C and sunny."
    elif "tokyo" in city.lower():
        return "The weather in Tokyo is 18°C with light rain."
    else:
        return f"Weather data for {city} is unavailable."

tools = [calculator, get_current_weather]
tools_dict = {tool.name: tool for tool in tools}

# 3. Simple Agent Function
# Since HuggingFace models don't support native tool calling, we use a simple prompt-based approach
def run_agent(query: str, max_iterations: int = 5):
    """Simple ReAct-style agent that manually handles tool calling."""
    tools_description = "\n".join([f"- {tool.name}: {tool.description}" for tool in tools])
    
    prompt_template = f"""You are a helpful assistant that can use tools to answer questions.

Available tools:
{tools_description}

When you need to use a tool, respond in this exact format:
Action: [tool_name]
Action Input: [input_to_tool]

For example:
Action: calculator
Action Input: 2 + 2

User question: {query}

Think step by step. If you need to use a tool, use the format above. Otherwise, provide a direct answer."""
    
    for iteration in range(max_iterations):
        response = llm.invoke(prompt_template)
        response_text = response.strip() if isinstance(response, str) else str(response).strip()
        
        # Check if the response contains an action
        action_match = re.search(r'Action:\s*(\w+)', response_text, re.IGNORECASE)
        if action_match:
            tool_name = action_match.group(1).lower()
            action_input_match = re.search(r'Action Input:\s*(.+?)(?:\n|$)', response_text, re.IGNORECASE | re.DOTALL)
            
            if tool_name in tools_dict and action_input_match:
                tool_input = action_input_match.group(1).strip()
                print(f"\n[Agent] Using tool: {tool_name} with input: {tool_input}")
                tool_result = tools_dict[tool_name].invoke(tool_input)
                print(f"[Tool Result]: {tool_result}")
                
                # Update prompt with observation
                prompt_template = f"""{prompt_template}

Observation: {tool_result}

Based on this observation, provide a final answer to the user's question: {query}"""
            else:
                # Tool not found or invalid input, return response
                return response_text
        else:
            # No action, return the response
            return response_text
    
    return response_text

print("Agent successfully initialized.")

# Run the agent with a query that requires the 'calculator' tool
print("\n--- Running Calculation Query ---")
result_calc = run_agent("What is the result of (120 + 55) * 3?")
print("\nFinal Result:", result_calc)

# Run the agent with a query that requires the 'get_current_weather' tool
print("\n--- Running Tool Use Query ---")
result_weather = run_agent("What is the weather like in Boston?")
print("\nFinal Result:", result_weather)