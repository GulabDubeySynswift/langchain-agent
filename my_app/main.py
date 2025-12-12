# my_app/main.py
import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from my_app.agents.main_agent import AgentExecutor
from langchain_core.messages import HumanMessage

import time
from fastapi import FastAPI, HTTPException
from my_app.schemas import AgentRequest, AgentResponse

app = FastAPI(
    title="LangChain Agent API",
    description="An API service powered by a LangGraph agent.",
    version="1.0.0"
)

@app.post("/agent/invoke", response_model=AgentResponse)
async def invoke_agent(request_body: AgentRequest):
    """
    Handles an incoming request, runs the LangGraph agent, and returns the result.
    """
    start_time = time.time()
    
    try:
        question = request_body.input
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

        end_time = time.time()

        return AgentResponse(
            output = final_message.content,
            took_seconds=round(end_time - start_time, 2)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error: {str(e)}"
        )