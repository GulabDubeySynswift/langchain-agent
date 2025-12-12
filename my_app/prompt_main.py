# my_app/main.py
import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from my_app.agents.main_agent import AgentExecutor
from langchain_core.messages import HumanMessage

def run_agent(question: str):
    """
    Runs the agent with an initial human message.
    """
    print(f"--- Human Question: {question} ---")
    
    # The input for the graph is the initial state
    initial_state = {"messages": [HumanMessage(content=question)]}
    
    # Invoke the compiled graph
    final_state = AgentExecutor.invoke(initial_state)

    # Print the final AI response
    final_message = final_state["messages"][-1]
    print("\n--- Final AI Response ---")
    print(final_message.content)
    print("-------------------------")


if __name__ == "__main__":
    # Example usage: Pass a question that requires tool use
    if len(sys.argv) > 1:
        user_question = " ".join(sys.argv[1:])
    else:
        user_question = "What is the weather in Tokyo right now? Then, summarize the answer."
        
    run_agent(user_question)