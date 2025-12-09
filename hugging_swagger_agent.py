import os
import json
import yaml
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.agent_toolkits.openapi.toolkit import OpenAPIToolkit
from langchain_community.agent_toolkits.json.toolkit import JsonSpec
from langchain_community.utilities.requests import TextRequestsWrapper
from langchain_community.agent_toolkits.openapi.base import create_openapi_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load environment variables from .env file
load_dotenv()

# --- 1. Load and Process the OpenAPI Specification ---

# Path to your specification file
API_SPEC_PATH = "swagger.json" # Change to .yaml if needed

def load_spec(file_path):
    """Loads a JSON or YAML OpenAPI spec."""
    if file_path.endswith('.yaml') or file_path.endswith('.yml'):
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_spec = yaml.safe_load(f)
    elif file_path.endswith('.json'):
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_spec = json.load(f)
    else:
        raise ValueError("Unsupported file format. Must be .json or .yaml")
    
    return raw_spec

# --- Corrected Initialization Block ---

try:
    # 1. Load the LLM - Using Hugging Face Inference API
    # Loads HUGGINGFACE_API_KEY from .env file or environment variables
    hf_token = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN")
    
    if not hf_token:
        print("Warning: HUGGINGFACE_API_KEY not found in environment variables.")
        print("You can either:")
        print("  1. Set HUGGINGFACE_API_KEY environment variable")
        print("  2. Run 'hf auth login' in your terminal")
        print("  3. Continue without token (may have rate limits)")
    
    # Use HuggingFaceEndpoint with a model that supports text-generation
    # For conversational models, we can use models like meta-llama/Llama-2-7b-chat-hf
    # or use a text-generation model like google/flan-t5-large
    llm = HuggingFaceEndpoint(
        repo_id="google/flan-t5-large",  # Text-generation model, change to your preferred model
        temperature=0,
        max_new_tokens=512,
        huggingfacehub_api_token=hf_token if hf_token else None
    )
    
    # 2. Load the API spec (as dictionary for OpenAPIToolkit)
    api_spec_dict = load_spec(API_SPEC_PATH)
    
    # 3. Create JsonSpec from the dictionary
    json_spec = JsonSpec(dict_=api_spec_dict)

    # 4. Create a TextRequestsWrapper 
    requests_wrapper = TextRequestsWrapper(
        headers={
            "Authorization": f"Bearer {os.getenv('API_TOKEN')}",
            "Content-Type": "application/json"
        }
    )

    # Create OpenAPIToolkit using the helper that builds the internal json_agent
    openapi_toolkit = OpenAPIToolkit.from_llm(
        llm=llm,
        json_spec=json_spec,
        requests_wrapper=requests_wrapper,
        allow_dangerous_requests=True
    )

    # then create the agent executor as before
    agent_executor = create_openapi_agent(
        llm,
        openapi_toolkit,
        verbose=True,
        allow_dangerous_requests=True
    )

    print(f"LangChain Agent initialized with Hugging Face model and API specification from {API_SPEC_PATH}.")

except Exception as e:
    print(f"Error initializing agent or loading spec: {e}")
    print("\nTo fix authentication issues:")
    print("  1. Set HUGGINGFACE_API_KEY environment variable:")
    print("     Windows PowerShell: $env:HUGGINGFACE_API_KEY='your_token_here'")
    print("     Windows CMD: set HUGGINGFACE_API_KEY=your_token_here")
    print("  2. Or run: hf auth login")
    print("  3. Get your API token from: https://huggingface.co/settings/tokens")
    print("\nAlso ensure the API_SPEC_PATH is correct.")
    exit()

# --- 2. Run the Agent ---

while True:
    user_query = input("\nEnter your request (e.g., 'give me all male staff' or 'exit'): ")

    if user_query.lower() in ["exit", "quit"]:
        print("Exiting agent.")
        break
        
    try:
        # The agent executor will handle the planning (which endpoint to call)
        # and the execution (making the actual request).
        response = agent_executor.invoke(
            {"input": user_query}
        )
        print(f"\n Final Answer: {response['output']}")

    except Exception as e:
        print(f"\nAn error occurred: {e}")