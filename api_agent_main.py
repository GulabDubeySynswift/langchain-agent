import os
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tools.fetch_api import FetchApi

# --- 1. Define a Tool ---
@tool
def run_quick(endpoint: str) -> str:
    """
    Runs a quick GET request to a specified API endpoint.
    This tool is used to fetch data like user or workspace lists from the retail API.

    :param endpoint: The API path to fetch data from, e.g., 'user' or 'workspace'.
    :return: The JSON response data as a string.
    """
    print("Running quick API call demo...", endpoint)
    fetch = FetchApi()
    # example: GET /products
    try:
        data = fetch.get(endpoint)
        print("Response Data:", data)
        return data
    except Exception as e:
        print("API call failed:", e)
        return


try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
except Exception as e:
    print(f"Error: Could not initialize ChatGoogleGenerativeAI. Make sure the GEMINI_API_KEY environment variable is set. Details: {e}")
    exit()

agent_executor = create_agent(
    model=llm,
    tools=[run_quick],
     # The system prompt guides the agent's behavior.
    system_prompt="You are a friendly and helpful retail assistant. Use the 'run_quick' tool and figure out api endpoints e.g. user or workspace list."
) 

print("LangChain Agent initialized with Gemini model.")

while True:
    user_query = input("\nEnter your request (e.g., 'give me all male staff' or 'exit'): ")

    if user_query.lower() in ["exit", "quit"]:
        print("Exiting agent.")
        break

    if user_query.lower() in ["api"]:
        run_quick()
        break

    try:
        response = agent_executor.invoke(
                # {"input": user_query}
                 {"messages": [HumanMessage(content=user_query)]}
            )
        # print(f"\n Final Answer: {response['output']}")
        print(f"\n Final Answer: {response['messages'][-1].content}")

    except Exception as e:
        print(f"\nAn error occurred: {e}")
        # print("Please ensure your GOOGLE_API_KEY is set correctly.")
