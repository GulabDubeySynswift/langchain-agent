"""
Swagger API Agent using Claude (Anthropic)
===========================================
This agent uses Claude LLM to intelligently call API endpoints based on a Swagger/OpenAPI specification.
It can understand natural language queries and automatically select the appropriate endpoint to call.

Requirements:
- ANTHROPIC_API_KEY: Your Anthropic API key
- API_TOKEN: Bearer token for authenticating with the target API
- swagger.json: OpenAPI specification file

Usage:
    python swagger_claude_agent.py
"""

import os
import json
import yaml
import sys
import requests
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.agent_toolkits.openapi.toolkit import OpenAPIToolkit
from langchain_community.agent_toolkits.json.toolkit import JsonSpec
from langchain_community.utilities.requests import TextRequestsWrapper
from langchain_community.agent_toolkits.openapi.base import create_openapi_agent

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
API_SPEC_PATH = "swagger.json"  # Path to OpenAPI/Swagger specification file
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-3-5-haiku-20241022")  # Claude model to use

# Available Claude models:
# - claude-3-5-haiku-20241022 (fastest, recommended)
# - claude-3-5-sonnet-20241022 (balanced)
# - claude-3-opus-20240229 (most capable)
# - claude-3-haiku-20240307 (older, cheaper)


def load_spec(file_path: str) -> dict:
    """
    Loads a JSON or YAML OpenAPI/Swagger specification file.
    
    Args:
        file_path: Path to the specification file
        
    Returns:
        Dictionary containing the OpenAPI specification
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file format is unsupported
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Specification file not found: {file_path}")
    
    if file_path.endswith('.yaml') or file_path.endswith('.yml'):
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_spec = yaml.safe_load(f)
    elif file_path.endswith('.json'):
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_spec = json.load(f)
    else:
        raise ValueError("Unsupported file format. Must be .json, .yaml, or .yml")
    
    return raw_spec


def test_api_connection(base_url: str, api_token: str) -> bool:
    """
    Test the API connection with the provided token.
    
    Args:
        base_url: Base URL of the API
        api_token: Bearer token for authentication
        
    Returns:
        True if connection is successful, False otherwise
    """
    try:
        # Test with a simple endpoint that should work
        test_url = f"{base_url.rstrip('/')}/api/user"
        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        print(f"\n🔍 Testing API connection...")
        print(f"   URL: {test_url}")
        print(f"   Token: {api_token[:10]}...{api_token[-5:] if len(api_token) > 15 else '***'}")
        
        response = requests.get(test_url, headers=headers, timeout=10)
        
        print(f"   Status Code: {response.status_code}")
        
        if response.status_code == 200:
            print("   ✅ API connection successful!")
            return True
        elif response.status_code == 401:
            print("   ❌ Authentication failed - Invalid or expired token")
            print(f"   Response: {response.text[:200]}")
            return False
        elif response.status_code == 404:
            print("   ⚠️  Endpoint returned 404 - This might be expected if no data exists")
            print(f"   Response: {response.text[:200]}")
            # Check if it's an authentication issue or just no data
            if "unauthorized" in response.text.lower() or "token" in response.text.lower():
                print("   ❌ This appears to be an authentication issue")
                return False
            else:
                print("   ℹ️  This might be a valid response (no data found)")
                return True  # Still consider it successful if it's just "no data"
        else:
            print(f"   ⚠️  Unexpected status code: {response.status_code}")
            print(f"   Response: {response.text[:200]}")
            return True  # Continue anyway, might be a valid response
            
    except requests.exceptions.RequestException as e:
        print(f"   ❌ Connection error: {e}")
        return False
    except Exception as e:
        print(f"   ❌ Error testing connection: {e}")
        return False


def validate_environment() -> tuple[str, str]:
    """
    Validates that all required environment variables are set.
    
    Returns:
        Tuple of (anthropic_api_key, api_token)
        
    Raises:
        ValueError: If required environment variables are missing
    """
    anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')
    api_token = os.getenv('API_TOKEN')
    
    errors = []
    
    if not anthropic_api_key:
        errors.append(
            "ANTHROPIC_API_KEY is not set. "
            "Get your API key from: https://console.anthropic.com/"
        )
    
    if not api_token:
        errors.append(
            "API_TOKEN is not set. "
            "This is the Bearer token for authenticating with the target API."
        )
    
    if errors:
        error_msg = "\n".join([f"  - {error}" for error in errors])
        raise ValueError(
            f"Missing required environment variables:\n{error_msg}\n\n"
            "Please set these in your .env file or as environment variables."
        )
    
    return anthropic_api_key, api_token


def initialize_agent():
    """
    Initializes the LangChain agent with Claude LLM and OpenAPI toolkit.
    
    Returns:
        Agent executor ready to process queries
    """
    try:
        # 1. Validate environment variables
        anthropic_api_key, api_token = validate_environment()
        
        # 2. Load the LLM (Claude)
        print(f"Initializing Claude LLM with model: {CLAUDE_MODEL}...")
        llm = ChatAnthropic(
            model=CLAUDE_MODEL,
            temperature=0,
            api_key=anthropic_api_key
        )
        
        # 3. Load the API specification
        print(f"Loading API specification from: {API_SPEC_PATH}...")
        api_spec_dict = load_spec(API_SPEC_PATH)
        
        # Extract API info for display
        api_title = api_spec_dict.get('info', {}).get('title', 'Unknown API')
        api_version = api_spec_dict.get('info', {}).get('version', 'Unknown')
        servers = api_spec_dict.get('servers', [])
        base_url = servers[0].get('url', 'Unknown') if servers else 'Unknown'
        
        print(f"  API: {api_title} v{api_version}")
        print(f"  Base URL: {base_url}")
        
        # 4. Test API connection before proceeding
        if base_url != 'Unknown':
            connection_ok = test_api_connection(base_url, api_token)
            if not connection_ok:
                print("\n⚠️  Warning: API connection test failed, but continuing anyway...")
                print("   The agent may not work correctly. Please verify your API_TOKEN.\n")
        
        # 5. Create JsonSpec from the dictionary
        json_spec = JsonSpec(dict_=api_spec_dict)
        
        # 6. Create TextRequestsWrapper with authentication headers
        print("Setting up API authentication...")
        # Ensure token doesn't have extra whitespace
        api_token = api_token.strip()
        requests_wrapper = TextRequestsWrapper(
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
                "Accept": "application/json"
            }
        )
        
        # 7. Create OpenAPIToolkit
        print("Creating OpenAPI toolkit...")
        # The swagger spec uses "sanctum" security scheme with Authorization header
        # We pass api_key to help OpenAPIToolkit resolve authentication from swagger spec
        try:
            openapi_toolkit = OpenAPIToolkit.from_llm(
                llm=llm,
                json_spec=json_spec,
                requests_wrapper=requests_wrapper,
                api_key=api_token,  # Helps resolve authentication from the spec
                allow_dangerous_requests=True
            )
        except TypeError:
            # If api_key parameter is not supported, try without it
            print("   Note: Using requests_wrapper headers for authentication...")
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
        
        print(f"\n{'='*60}")
        print("✅ Agent initialized successfully!")
        print(f"{'='*60}")
        print(f"Model: {CLAUDE_MODEL}")
        print(f"API: {api_title} v{api_version}")
        print(f"Base URL: {base_url}")
        print(f"{'='*60}\n")
        
        return agent_executor
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print(f"Please ensure {API_SPEC_PATH} exists in the current directory.")
        sys.exit(1)
    except ValueError as e:
        print(f"❌ Configuration Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error initializing agent: {e}")
        print("\nTroubleshooting:")
        print("  1. Check that ANTHROPIC_API_KEY is set correctly")
        print("  2. Check that API_TOKEN is set correctly")
        print("  3. Verify that swagger.json is valid OpenAPI 3.0 specification")
        print("  4. Ensure you have internet connectivity")
        sys.exit(1)


def print_examples():
    """Print example queries to help users understand what they can ask."""
    examples = [
        "List all users",
        "Get user profile with ID 1",
        "Show me all brands",
        "Create a new category",
        "Get inventory initial details",
        "List all workspaces",
    ]
    
    print("Example queries you can try:")
    for i, example in enumerate(examples, 1):
        print(f"  {i}. {example}")
    print()


def main():
    """Main function to run the agent in interactive mode."""
    # Initialize the agent and get base URL
    try:
        # Load spec to get base URL for error messages
        api_spec_dict = load_spec(API_SPEC_PATH)
        servers = api_spec_dict.get('servers', [])
        base_url = servers[0].get('url', 'http://192.168.1.6:8000') if servers else 'http://192.168.1.6:8000'
    except:
        base_url = 'http://192.168.1.6:8000'  # Default fallback
    
    # Initialize the agent
    agent_executor = initialize_agent()
    
    # Print welcome message and examples
    print("🤖 Swagger API Agent is ready!")
    print("You can ask questions in natural language, and I'll call the appropriate API endpoints.\n")
    print_examples()
    print("Type 'exit' or 'quit' to stop.\n")
    
    # Interactive loop
    while True:
        try:
            user_query = input("💬 Your request: ").strip()
            
            if not user_query:
                continue
                
            if user_query.lower() in ["exit", "quit", "q"]:
                print("\n👋 Goodbye!")
                break
            
            # Process the query
            print("\n" + "="*60)
            print("Processing your request...")
            print("="*60 + "\n")
            
            response = agent_executor.invoke({"input": user_query})
            
            print("\n" + "="*60)
            print("📋 Response:")
            print("="*60)
            print(response['output'])
            print("="*60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {e}")
            error_str = str(e).lower()
            
            if "404" in error_str or "not found" in error_str:
                print("\n💡 Troubleshooting 404 errors:")
                print("   1. Verify your API_TOKEN is valid and not expired")
                print("   2. Check if the endpoint requires specific query parameters")
                print("   3. Ensure the token has proper permissions for the requested resource")
                print("   4. Try testing the endpoint directly with curl or Postman:")
                print(f"      curl -H 'Authorization: Bearer YOUR_TOKEN' {base_url}/api/user")
                print("\n   Note: A 404 'Data not found' might mean:")
                print("   - The endpoint works but there's no data in the database")
                print("   - The authentication token doesn't have access to that resource")
                print("   - The request format is incorrect")
            elif "401" in error_str or "unauthorized" in error_str:
                print("\n💡 Authentication issue:")
                print("   1. Your API_TOKEN may be invalid or expired")
                print("   2. Check if the token format is correct (should be a Bearer token)")
                print("   3. Verify the token in your .env file")
            
            print("\nPlease try rephrasing your query or check the API connection.\n")


if __name__ == "__main__":
    main()
