import os
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional, Literal
import getpass # Used to safely get the API key if not in .env

# --- Import the Gemini LLM ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
load_dotenv()

# --- Authorization Variable ---
# Retrieve the API key from environment variables.
# You could also use a system like ContextVar for production, but this is simpler.
API_AUTH_KEY = os.getenv("API_TOKEN")
print(f"Using placeholder/env authorization key: {API_AUTH_KEY}")


# --- 1. Define Structured Tools (API Wrappers) with Auth ---

# Schema for the /user API endpoint
class UserQuery(BaseModel):
    """Input schema for the get_users_api tool."""
    gender: Optional[Literal["male", "female"]] = Field(
        None, description="Optional filter to get users by gender. Must be 'male' or 'female'."
    )
    limit: Optional[int] = Field(
        10, description="Maximum number of users to retrieve (default is 10)."
    )

@tool(args_schema=UserQuery)
def get_users_api(gender: Optional[str] = None, limit: Optional[int] = 10, auth_key: str = API_AUTH_KEY) -> str:
    """
    Retrieves a list of user records from the /user API endpoint.
    Use this tool when the user asks for 'users', 'staff', 'employees',
    and any optional filters like 'male', 'female', or a quantity.
    Requires an Authorization key for access.
    """
    # **Simulating the API call logic**
    base_url = "http://192.168.1.9:8000/api"
    params = {}

    if gender:
        params['gender'] = gender
    if limit is not None:
        params['limit'] = limit

    # Constructing the URL
    query_string = "&".join([f"{k}={v}" for k, v in params.items()])
    url = f"{base_url}?{query_string}" if query_string else base_url
    
    # --- Authorization Logic ---
    if auth_key != API_AUTH_KEY:
        return f"Authorization Failed for {url}. Invalid key provided: {auth_key[:5]}..."
    
    # In a real app, you'd set the header: headers = {"Authorization": f"Bearer {auth_key}"}
    
    # Placeholder return:
    if gender == 'female':
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved 5 female staff users."
    elif gender == 'male':
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved 8 male staff users."
    else:
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved {limit} total users."

# Schema for the /department API endpoint (No change in schema)
class DepartmentQuery(BaseModel):
    """Input schema for the get_departments_api tool."""
    name: Optional[str] = Field(
        None, description="Optional filter to get a specific department by its name."
    )

@tool(args_schema=DepartmentQuery)
def get_departments_api(name: Optional[str] = None, auth_key: str = API_AUTH_KEY) -> str:
    """
    Retrieves information about departments from the /department API endpoint.
    Use this tool when the user asks for 'departments', 'teams', or 'offices'.
    Requires an Authorization key for access.
    """
    # **Simulating the API call logic**
    base_url = "http://api.example.com/department"
    url = f"{base_url}?name={name}" if name else base_url
    
    # --- Authorization Logic ---
    if auth_key != API_AUTH_KEY:
        return f"Authorization Failed for {url}. Invalid key provided: {auth_key[:5]}..."

    # Placeholder return:
    if name:
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved details for the '{name}' department."
    else:
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved all 4 departments: HR, Finance, Engineering, Marketing."


# --- 2. Define the Gemini LLM and Tools List ---

# **Key Change:** Using ChatGoogleGenerativeAI (Gemini) instead of ChatOpenAI
# Using a model that supports tool calling like gemini-2.5-flash
try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
except Exception as e:
    print("Could not initialize ChatGoogleGenerativeAI. Is GOOGLE_API_KEY set?")
    print(f"Error: {e}")
    exit()
    
tools = [get_users_api, get_departments_api]

# --- 3. Create the Agent (Same structure, different LLM) ---

prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a helpful API agent powered by Gemini. Your task is to accurately translate the user's request "
     "into a tool call, correctly extracting all necessary parameters. You must only use the "
     "provided tools and generate a final, helpful response to the user based on the tool output. "
     "Note: All tools require an 'auth_key' which you should use the default value for, unless the user specifies a different one."
    ),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"), 
])

agent = create_tool_calling_agent(llm, tools, prompt)

# Create the Agent Executor (The runtime)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- 4. Interactive User Input and Test ---
print("\n" + "="*50)
print(" Gemini API Agent is Ready ")
print("="*50)

while True:
    user_query = input("\nEnter your request (e.g., 'give me all male staff' or 'exit'): ")
    
    if user_query.lower() in ["exit", "quit"]:
        print("Exiting agent.")
        break

    try:
        # Invoke the agent with the user's input
        response = agent_executor.invoke({"input": user_query})
        print(f"\n✅ Final Answer: {response['output']}")
        
        # Add a test for custom authorization key (if implemented)
        if "key" in user_query.lower() or "auth" in user_query.lower():
             print("\n--- Testing Failed Authorization Simulation ---")
             failed_query = "get all users with auth_key='BAD_KEY'"
             print(f"Simulating failed query: '{failed_query}'")
             # We can't directly inject the new key via the agent, but we can simulate the intent
             # by showing what happens when a bad key is generated/used.
             # For this structured example, the LLM will try to pass the 'auth_key' as a regular argument, 
             # which is the correct behavior for this tool setup.
             response_fail = agent_executor.invoke({"input": failed_query})
             print(f"\n❌ Final Answer (Failed Auth): {response_fail['output']}")

    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please ensure your GOOGLE_API_KEY is set correctly.")