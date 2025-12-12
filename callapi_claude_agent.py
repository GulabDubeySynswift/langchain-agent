import os
import yaml
import json
from typing import Optional

# Try to load from .env file if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional

from langchain_anthropic import ChatAnthropic
from langchain_community.agent_toolkits.openapi.spec import reduce_openapi_spec
from langchain_community.utilities import RequestsWrapper
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# --- Configuration ---
SWAGGER_FILE_PATH = "swagger.json"
BASE_URL = "http://192.168.1.14:8000"

# Get API keys from Environment Variables
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
API_TOKEN = os.getenv("API_TOKEN")

# Validate Anthropic API Key
if not ANTHROPIC_API_KEY:
    raise ValueError(
        "ANTHROPIC_API_KEY is not set. Please set it as an environment variable or in a .env file.\n"
        "Get your API key from: https://console.anthropic.com/"
    ) 

def load_openapi_spec(file_path):
    with open(file_path, 'r') as f:
        if file_path.endswith('.yaml') or file_path.endswith('.yml'):
            raw_spec = yaml.safe_load(f)
        else:
            raw_spec = json.load(f)
    return reduce_openapi_spec(raw_spec)

def create_auth_api_agent():
    # 1. Setup Authentication Headers
    # This dictionary will be added to every request the agent makes
    headers = {}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
        # headers["X-API-KEY"] = API_TOKEN  # Use this format if your API uses API Keys instead
        print("Authentication: Enabled (Bearer Token injected)")
    else:
        print("Authentication: Warning - No token found. Requests may fail.")

    # 2. Create the Requests Wrapper with Headers
    requests_wrapper = RequestsWrapper(headers=headers)

    # 3. Define the Universal API Tool
    @tool
    def call_api(method: str, endpoint: str, params: Optional[dict] = None, data: Optional[dict] = None):
        """
        Executes an API call using the pre-configured authentication headers.
        
        Args:
            method: GET, POST, PUT, DELETE.
            endpoint: The path (e.g. '/users').
            params: Query params for GET.
            data: JSON body for POST/PUT.
        """
        # Ensure endpoint starts with /
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"
            
        url = f"{BASE_URL}{endpoint}"
        
        try:
            print(f"  [Tool] {method} {url}...") # Logging for visibility
            if method.upper() == "GET":
                return requests_wrapper.get(url, params=params)
            elif method.upper() == "POST":
                return requests_wrapper.post(url, data=data)
            elif method.upper() == "PUT":
                return requests_wrapper.put(url, data=data)
            elif method.upper() == "DELETE":
                return requests_wrapper.delete(url)
            else:
                return f"Error: Unsupported method {method}"
        except Exception as e:
            return f"Error calling API: {str(e)}"

    # 4. Load Spec & Initialize
    # Load raw spec for JSON serialization in prompt
    with open(SWAGGER_FILE_PATH, 'r') as f:
        if SWAGGER_FILE_PATH.endswith('.yaml') or SWAGGER_FILE_PATH.endswith('.yml'):
            spec_dict = yaml.safe_load(f)
        else:
            spec_dict = json.load(f)
    
    # Also load reduced spec (in case needed for other purposes)
    spec = load_openapi_spec(SWAGGER_FILE_PATH)
    
    # Initialize Claude LLM with API key
    llm = ChatAnthropic(
        model="claude-3-5-haiku-20241022",
        temperature=0,
        api_key=ANTHROPIC_API_KEY
    )

    # 5. System Prompt (The Brain)
    # We explicitly tell Claude that Auth is handled automatically.
    system_prompt = f"""You are an API Assistant. You are already authenticated.
    
    API DEFINITION:
    ```json
    {json.dumps(spec_dict, indent=2)}
    ```

    INSTRUCTIONS:
    1. Translate user requests into API calls.
    2. Use the `call_api` tool. DO NOT worry about authentication headers/tokens; the tool handles them.
    3. If the user asks "Who am I?", check the /me or /profile endpoint if it exists.
    """

    # 6. Build Graph
    return create_react_agent(llm, tools=[call_api], prompt=system_prompt)

if __name__ == "__main__":
    if not os.path.exists(SWAGGER_FILE_PATH):
        print(f"File not found: {SWAGGER_FILE_PATH}")
    else:
        agent = create_auth_api_agent()
        print("\nAgent Ready. (Authenticated)")
        
        while True:
            user_input = input("\nUser: ")
            if user_input.lower() in ["quit", "exit"]:
                break
                
            events = agent.stream({"messages": [("user", user_input)]}, stream_mode="values")
            for event in events:
                if event["messages"][-1].type == "ai":
                    print(f"Agent: {event['messages'][-1].content}")