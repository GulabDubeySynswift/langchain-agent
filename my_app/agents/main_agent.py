# my_app/agents/main_agent.py
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.base import BaseCheckpointSaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.runnables import Runnable
from my_app.components.llm_setup import LLM
from my_app.tools.search_tool import AVAILABLE_TOOLS

# 1. Define the Graph State
class AgentState(TypedDict):
    """
    Represents the state of our agent's graph.
    Messages is a list of all chat history.
    """
    messages: Annotated[List[BaseMessage], lambda x, y: x + y] # Appends new messages

# 2. Setup the Agent Runnable
tools_with_llm = LLM.bind_tools(AVAILABLE_TOOLS)

def agent_node(state: AgentState):
    """The main node where the LLM decides on the next action (tool call or final answer)."""
    messages = state["messages"]
    response = tools_with_llm.invoke(messages)
    return {"messages": [response]}

# 3. Define the Tool-Calling Node
def tool_node(state: AgentState):
    """The node where actual tool execution takes place."""
    messages = state["messages"]
    last_message = messages[-1]
    
    # Process all function calls from the AI's response
    tool_messages = []
    if last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            # Look up the tool by name and execute it
            tool_name = tool_call['name']
            tool_func = next(t for t in AVAILABLE_TOOLS if t.name == tool_name)
            
            # Execute the tool and create a ToolMessage
            # Anthropic uses ToolMessage instead of FunctionMessage
            output = tool_func.invoke(tool_call['args'])
            tool_messages.append(
                ToolMessage(
                    content=str(output),
                    tool_call_id=tool_call['id'] # Important for linking back
                )
            )
    return {"messages": tool_messages}

# 4. Define the Deciding Edge (Router)
def should_continue(state: AgentState) -> str:
    """Decides whether to continue the loop (call tool) or end (final answer)."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        # The AI decided to call a tool
        return "continue_tool"
    else:
        # The AI gave a final answer
        return "end"

# 5. Build the LangGraph
def build_agent_graph(checkpoint: BaseCheckpointSaver = None) -> Runnable:
    """Constructs and compiles the main agent graph."""
    workflow = StateGraph(AgentState)

    # Define the nodes
    workflow.add_node("agent", agent_node)
    workflow.add_node("tool", tool_node)

    # Set the entry point
    workflow.set_entry_point("agent")

    # Define the edges (transitions)
    # 1. From Agent Node, decide to call tool or end
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue_tool": "tool",
            "end": END,
        },
    )

    # 2. After Tool Node, always loop back to the Agent Node
    workflow.add_edge("tool", "agent")

    # Compile the graph
    return workflow.compile(checkpointer=checkpoint)

# Instantiate the compiled graph
AgentExecutor = build_agent_graph()