import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Load environment variables
load_dotenv()

# --- Configuration ---
# You can use an open-source embedding model for LlamaIndex
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.chunk_size = 512 # Set a good chunk size for RAG

# 1. Load Documents
# Place your files (PDFs, TXTs) in a directory named 'data'
documents = SimpleDirectoryReader("./data").load_data()

# 2. Create the Index
index = VectorStoreIndex.from_documents(documents)

print("LlamaIndex successfully created the Vector Store Index.")
# We will save the index for persistent storage in a real application, 
# but for simplicity, we'll keep it in memory for this demo.

# --- LangChain Setup ---
# 1. Initialize Claude LLM
# Check for Anthropic API key
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

if not anthropic_api_key:
    raise ValueError(
        "Anthropic API key not found. Please set the ANTHROPIC_API_KEY environment variable.\n"
        "You can either:\n"
        "  1. Set ANTHROPIC_API_KEY in your .env file\n"
        "  2. Set ANTHROPIC_API_KEY as an environment variable\n"
        "Get your API key from: https://console.anthropic.com/"
    )

claude_llm = ChatAnthropic(
    model_name="claude-3-5-haiku-20241022", # Use your preferred Claude model
    temperature=0.0,
    api_key=anthropic_api_key
)

# 2. Create a LlamaIndex Retriever (using the index from 3.1)
# Convert the LlamaIndex object into a LangChain-compatible Retriever
retriever = index.as_retriever(similarity_top_k=3)

# 3. Define the Prompt Template
system_prompt = (
    "You are an expert Q&A assistant. Use ONLY the following retrieved "
    "context to answer the user's question. If the answer is not in the "
    "context, state clearly that you cannot find the answer in the provided documents."
    "\n\nContext: {context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# 4. Build the Chain using LCEL (LangChain Expression Language)
# Convert LlamaIndex retriever to LangChain-compatible function
def retrieve_and_format(query: str):
    """Retrieve documents using LlamaIndex retriever and format them"""
    # Retrieve using LlamaIndex retriever
    nodes = retriever.retrieve(query)
    # Convert LlamaIndex nodes to formatted text
    formatted_context = "\n\n".join([node.text for node in nodes])
    return formatted_context

# Create a runnable that retrieves and formats context
retrieve_runnable = RunnableLambda(retrieve_and_format)

# Create the retrieval chain using LCEL
retrieval_chain = (
    {"context": retrieve_runnable, "input": RunnablePassthrough()}
    | prompt
    | claude_llm
    | StrOutputParser()
)

# 5. Run the Query
user_query = "What is the key risk management strategy mentioned in the document?"
print(f"\n--- User Query ---\n{user_query}")

response = retrieval_chain.invoke(user_query)

print("\n--- Claude's Final Answer ---\n")
print(response)

# Optional: Print the context retrieved by LlamaIndex
# print("\n--- Retrieved Context (from LlamaIndex) ---")
# for doc in response["context"]:
#     print(f"- {doc.page_content[:100]}...") # Print first 100 chars of each chunk