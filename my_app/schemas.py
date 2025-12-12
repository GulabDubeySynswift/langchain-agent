# my_app/schemas.py (or similar location)

from pydantic import BaseModel, Field

class AgentRequest(BaseModel):
    """Schema for the incoming API request."""
    
    # The user's input query
    input: str = Field(
        ..., 
        description="The user's question or command for the agent."
    )
    
    # Optional field for conversational context/session
    session_id: str = Field(
        None, 
        description="A unique ID to track conversation history (if using memory/checkpoints)."
    )

class AgentResponse(BaseModel):
    """Schema for the outgoing API response."""
    
    # The final answer from the agent
    output: str = Field(
        ..., 
        description="The final, generated response from the AI agent."
    )
    
    # Optional field to show processing time
    took_seconds: float = Field(
        None, 
        description="The time taken to process the request."
    )