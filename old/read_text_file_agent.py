import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model

# --- Dummy Embeddings for testing ---
class DummyEmbeddings:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.0]*10 for _ in texts]  # 10-dimensional dummy vectors
    def embed_query(self, text: str) -> List[float]:
        return [0.0]*10
llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
# --- File to read ---
file_path = "example.txt"  # replace with your file
with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

# --- Split text into chunks ---
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n"]  # list of separators to try
)
texts = splitter.split_text(text)

# --- Initialize Chroma with DummyEmbeddings ---
CHROMA_DIR = "./db/chroma"
embeddings = DummyEmbeddings()
vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

# Add documents to Chroma and persist
vectordb.add_texts(texts)
# vectordb.persist()

# --- Create retriever ---
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

print("Ready. Ask questions about your text file (type 'exit' to quit).")

while True:
    query = input("\nYou: ").strip()
    if query.lower() in ("exit", "quit"):
        break

    try:
        docs = retriever._get_relevant_documents(query, run_manager=None)
    except Exception as e:
        print("[error] Failed to retrieve documents:", e)
        continue

    context_text = "\n\n".join([d.page_content for d in docs if d.page_content])

    prompt = f"""You are a helpful assistant.
Answer the question using the following context:

{context_text}

Question: {query}
Answer:"""

    try:
        # Generate response using the chat model directly
        resp = llm.invoke(prompt)        
        print(resp.content)
    except Exception as e:
        print("[error] Failed to generate response:", e)