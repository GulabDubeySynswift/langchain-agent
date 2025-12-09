import os
from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from typing import List

CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./db/chroma")

# --- Define a fallback dummy embedding class ---
class DummyEmbeddings:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.0] * 10 for _ in texts]  # 10-dim dummy vectors

    def embed_query(self, text: str) -> List[float]:
        return [0.0] * 10

# --- Init Gemini chat model ---
llm = init_chat_model("gemini-2.1-pro", model_provider="google_genai")

# --- Try initializing Google embeddings, fallback to DummyEmbeddings if quota fails ---
try:
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    # quick test: embed a dummy query to see if quota allows
    embeddings.embed_query("test")
except Exception as e:
    print("[warning] Google Gemini embeddings unavailable or quota exceeded. Using DummyEmbeddings for testing.")
    print("Error details:", str(e))
    embeddings = DummyEmbeddings()

# --- Init vectorstore ---
vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
retriever = vectordb.as_retriever(search_kwargs={"k": 4})

print("Ready. Ask questions (type 'exit' to quit).", )

while True:
    query = input("\nYou: ").strip()
    if query.lower() in ("exit", "quit"):
        break

    # Retrieve relevant documents
    try:
        docs = retriever._get_relevant_documents(query, run_manager=None)
    except Exception as e:
        print("[error] Failed to retrieve documents:", e)
        continue

    context_text = "\n\n".join([d.page_content for d in docs if d.page_content])

    # Build prompt for Gemini
    prompt = f"""You are a helpful assistant.
Answer the question using the following context:

{context_text}

Question: {query}
Answer:"""

    # Generate answer
    try:
        resp = llm.generate([{"role": "user", "content": prompt}])
        answer = resp.generations[0][0].text
        print("\nAnswer:\n", answer)
    except Exception as e:
        print("[error] Failed to generate response:", e)
