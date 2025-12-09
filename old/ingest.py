# ingest.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./db/chroma")

# --- imports (robust Windows-safe imports with fallbacks) ---
# PDF loader (preferred: langchain_unstructured)
try:
    from langchain_unstructured import UnstructuredLoader
except Exception:
    # fallback to older community loader if available
    try:
        from langchain_community.document_loaders.pebblo_unstructured import UnstructuredFileLoader as UnstructuredLoader
    except Exception:
        UnstructuredLoader = None

# Text loader (import the submodule to avoid importing linux-only modules)
try:
    from langchain_community.document_loaders.text import TextLoader
except Exception:
    TextLoader = None

# Text splitter
try:
    # newer packaging
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    # fallback path
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except Exception:
        RecursiveCharacterTextSplitter = None

# Embeddings (Google Gemini integration)
try:
    # newer packaging
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
except Exception:
    # fallback path
    try:
        from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
    except Exception:
        GoogleGenerativeAIEmbeddings = None

# Vectorstore (Chroma) via community package
try:
    from langchain_community.vectorstores import Chroma
except Exception:
    Chroma = None

# --- helpers ---
def load_files(directory):
    docs = []
    p = Path(directory)
    if not p.exists():
        print(f"[error] data directory '{directory}' not found.")
        return docs

    for path in sorted(p.iterdir()):
        if path.suffix.lower() not in {".pdf", ".md", ".txt"}:
            continue

        print(f"[info] attempting to load: {path.name}")
        try:
            if path.suffix.lower() == ".pdf":
                if UnstructuredLoader is None:
                    raise RuntimeError(
                        "No PDF loader available. Install 'langchain_unstructured' and 'unstructured[pdf]'."
                    )
                loader = UnstructuredLoader(str(path))
            else:
                if TextLoader is None:
                    raise RuntimeError(
                        "No TextLoader available. Install 'langchain-community' (and import submodule correctly)."
                    )
                loader = TextLoader(str(path), encoding="utf8")

            loaded = loader.load()
            print(f"  loaded -> {len(loaded)} Document(s)")
            # debug snippet
            for i, d in enumerate(loaded[:2], 1):
                content = d.page_content or ""
                snippet = content[:200].replace("\n", " ").strip()
                meta_src = d.metadata.get("source", "unknown") if hasattr(d, "metadata") else "unknown"
                print(f"    doc[{i}] len={len(content)} source={meta_src} snippet={snippet!r}")
            docs.extend(loaded)
        except Exception as e:
            print(f"  [failed] {path.name}: {e}")
    return docs

def main():
    # pre-checks
    if GoogleGenerativeAIEmbeddings is None:
        print("[error] GoogleGenerativeAIEmbeddings not available. Install 'langchain-google-genai'.")
        return
    if Chroma is None:
        print("[error] Chroma vectorstore not available. Install 'langchain-community' or 'chromadb'.")
        return

    print("Loading files...")
    docs = load_files(DATA_DIR)
    if not docs:
        print("No documents loaded. Put PDFs/TXT/MD files in the data/ folder and ensure required packages are installed.")
        return

    print("Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = splitter.split_documents(docs)
    print(f"Split into {len(split_docs)} chunk(s)")

    if len(split_docs) == 0:
        print("No chunks produced. Debugging document lengths:")
        for i, d in enumerate(docs, 1):
            length = len(d.page_content or "")
            src = d.metadata.get("source", "unknown") if hasattr(d, "metadata") else "unknown"
            print(f"  {i}. source={src} len={length}")
        print("If lengths are 0, ensure the loader parsed content correctly (install unstructured[pdf] for PDFs).")
        return

    # Initialize embeddings — model is required
    # Replace the model string below if your Google account requires a different embedding model id.
    print("Initializing embeddings (Google Generative AI embeddings)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # Build / persist Chroma vectorstore
    print("Creating/persisting Chroma vectorstore...")
    vectordb = Chroma.from_documents(documents=split_docs, embedding=embeddings, persist_directory=CHROMA_DIR)
    vectordb.persist()
    print(f"Persisted vectorstore at {CHROMA_DIR}")

if __name__ == "__main__":
    main()
