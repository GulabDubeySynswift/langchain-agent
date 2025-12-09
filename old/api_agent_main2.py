import os
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage

# --- 1. Define a Tool ---
@tool
def check_inventory(product_name: str) -> str:
    """
    Checks the current stock level for a given product.
    Use this tool for questions about product availability.
    """
    if "laptop" in product_name.lower():
        return "The Premium Laptop is currently in stock (25 units remaining)."
    elif "keyboard" in product_name.lower():
        return "The Mechanical Keyboard is out of stock until next week."
    else:
        return f"Inventory status for '{product_name}' is unknown."


try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
except Exception as e:
    print(f"Error: Could not initialize ChatGoogleGenerativeAI. Make sure the GEMINI_API_KEY environment variable is set. Details: {e}")
    exit()

agent_executor = create_agent(
    model=llm,
    tools=[check_inventory],
     # The system prompt guides the agent's behavior.
    system_prompt="You are a friendly and helpful retail assistant. Use the 'check_inventory' tool for any stock-related questions."
) 

print("LangChain Agent initialized with Gemini model.")

while True:
    user_query = input("\nEnter your request (e.g., 'give me all male staff' or 'exit'): ")

    if user_query.lower() in ["exit", "quit"]:
        print("Exiting agent.")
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
