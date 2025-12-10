import os
# os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..." # Uncomment and add key here or set in terminal
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import Tool
try:
    from langchain.agents import create_agent
except ImportError:
    from langgraph.prebuilt import create_react_agent as create_agent

load_dotenv()

# --- Configuration ---
PDF_PATH = "./data/leave-policy.pdf"  # <--- REPLACE WITH YOUR PDF FILE PATH

def create_pdf_agent(pdf_path):
    print(f"Processing {pdf_path}...")
    
    # 1. Load the PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    # 2. Split text into chunks (better for search)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    
    # 3. Create Embeddings & Vector Store
    # We use HuggingFace (local/free) embeddings to avoid extra API costs
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    print("Creating vector index (this may take a moment)...")
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    # 4. Create a Retriever Tool
    # This tool allows the agent to "query" the PDF database
    retriever = vectorstore.as_retriever()
    
    def search_pdf(query: str) -> str:
        """Searches and returns excerpts from the PDF document. Use this whenever you need to answer questions about the file content."""
        docs = retriever._get_relevant_documents(query, run_manager=None)
        return "\n\n".join([doc.page_content for doc in docs])
    
    tool = Tool(
        name="search_pdf",
        description="Searches and returns excerpts from the PDF document. Use this whenever you need to answer questions about the file content.",
        func=search_pdf
    )
    tools = [tool]
    
    # 5. Initialize Claude (LLM)
    # Using Claude 3.5 Sonnet model
    llm = ChatAnthropic(
        model="claude-3-5-haiku-20241022",
        temperature=0
    )
    
    # 6. Create the Agent using LangGraph
    # This replaces the old 'AgentExecutor'
    agent_executor = create_agent(llm, tools)
    
    return agent_executor


# --- Main Execution ---
if __name__ == "__main__":
    # Check if file exists
    if not os.path.exists(PDF_PATH):
        print(f"Error: File '{PDF_PATH}' not found. Please create a dummy PDF or update the path.")
    else:
        # Build the agent
        agent = create_pdf_agent(PDF_PATH)
        
        print("\nAgent ready! Ask questions about your PDF (type 'exit' to quit).")
        
        while True:
            user_input = input("\nUser: ")
            if user_input.lower() in ["exit", "quit"]:
                break
            
            # Run the agent
            # The agent determines if it needs to use the 'search_pdf' tool or just chat
            events = agent.stream(
                {"messages": [("user", user_input)]},
                stream_mode="values"
            )
            
            # Print the final response
            for event in events:
                # We only want to print the final message from the assistant
                message = event["messages"][-1]
                if message.type == "ai":
                    print(f"Agent: {message.content}")
