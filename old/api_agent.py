# api_agent.py
import os
import re
import sys
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional, Literal
import getpass

# Load environment variables
load_dotenv()

# --- Authorization Variable ---
API_AUTH_KEY = os.getenv("API_TOKEN")
if not API_AUTH_KEY:
    API_AUTH_KEY = getpass.getpass("Enter API token (or set API_TOKEN in .env): ").strip()
print(f"Using authorization key starts with: {API_AUTH_KEY[:5]}...")

# --- Tool functions (same logic as your original tools, but plain functions) ---

class UserQuery(BaseModel):
    gender: Optional[Literal["male", "female"]] = Field(None)
    limit: Optional[int] = Field(10)

def get_users_api(gender: Optional[str] = None, limit: Optional[int] = 10, auth_key: str = API_AUTH_KEY) -> str:
    base_url = "http://192.168.1.9:8000/api/users"
    params = {}
    if gender:
        params['gender'] = gender
    if limit is not None:
        params['limit'] = limit
    query_string = "&".join([f"{k}={v}" for k, v in params.items()])
    url = f"{base_url}?{query_string}" if query_string else base_url

    if auth_key != API_AUTH_KEY:
        return f"Authorization Failed for {url}. Invalid key provided: {auth_key[:5]}..."

    if gender == 'female':
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved 5 female staff users."
    elif gender == 'male':
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved 8 male staff users."
    else:
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved {limit} total users."

class DepartmentQuery(BaseModel):
    name: Optional[str] = Field(None)

def get_departments_api(name: Optional[str] = None, auth_key: str = API_AUTH_KEY) -> str:
    base_url = "http://api.example.com/department"
    url = f"{base_url}?name={name}" if name else base_url

    if auth_key != API_AUTH_KEY:
        return f"Authorization Failed for {url}. Invalid key provided: {auth_key[:5]}..."

    if name:
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved details for the '{name}' department."
    else:
        return f"Called API: {url} with Auth Key: {auth_key[:5]}... Retrieved all 4 departments: HR, Finance, Engineering, Marketing."

# --- Optional Gemini LLM for rephrasing output (if available) ---
USE_LLM = False
llm = None
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    # Try to instantiate; if this fails, we'll still keep going without LLM rephrasing.
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    USE_LLM = True
    print("Gemini LLM (ChatGoogleGenerativeAI) loaded — will use it to rephrase outputs.")
except Exception:
    print("ChatGoogleGenerativeAI not available or failed to initialize. Running without LLM rephrase.")

def rephrase_with_llm(text: str) -> str:
    """
    Use Gemini to rephrase the tool output into a friendly response.
    If Gemini is not available, return text unchanged.
    """
    if not USE_LLM:
        return text
    try:
        # ChatGoogleGenerativeAI typically supports .generate or simple call,
        # but to keep safe across versions, try a few options.
        if hasattr(llm, "generate"):
            # some wrappers expect a list of messages; keep it simple:
            out = llm.generate([{"role":"user","content":f"Rephrase the following in a friendly user-facing message:\n\n{text}"}])
            # Try to extract text safely:
            # Many implementations return .generations -> list(list(G)) structure
            gens = getattr(out, "generations", None)
            if gens:
                # pick first candidate's text if present
                try:
                    return gens[0][0].text
                except Exception:
                    pass
            # fallback to string conversion
            return str(out)
        elif callable(llm):
            return llm(f"Rephrase: {text}")
        elif hasattr(llm, "predict"):
            return llm.predict(f"Rephrase: {text}")
        else:
            return text
    except Exception:
        return text

# --- Simple parser that maps user text to tool calls ---
def parse_and_call(user_query: str) -> str:
    q = user_query.strip().lower()

    # extract explicit auth_key if provided like auth_key=BAD_KEY or auth=BAD_KEY
    auth_match = re.search(r"(?:auth_key|auth|key)\s*[:=]\s*'?(?P<key>[^'\s]+)'?", user_query, flags=re.I)
    auth_key = auth_match.group("key") if auth_match else API_AUTH_KEY

    # users request
    if re.search(r"\b(user|users|staff|employees)\b", q):
        # gender
        gender = None
        if re.search(r"\bfemale\b", q):
            gender = "female"
        elif re.search(r"\bmale\b", q):
            gender = "male"
        # limit: look for 'limit 5' or '5 users'
        limit = None
        m = re.search(r"limit\s*[:=]?\s*(\d+)", q)
        if m:
            limit = int(m.group(1))
        else:
            m2 = re.search(r"(\d+)\s+(?:users|staff|employees)\b", q)
            if m2:
                limit = int(m2.group(1))

        if limit is None:
            limit = 10

        result = get_users_api(gender=gender, limit=limit, auth_key=auth_key)
        return rephrase_with_llm(result)

    # departments
    if re.search(r"\b(departments|department|teams|offices)\b", q):
        # check for department name
        name_match = re.search(r"(?:department|team|office)\s+(?:named\s+)?'?(?P<name>[a-zA-Z0-9_\- ]+)'?", user_query, flags=re.I)
        name = None
        if name_match:
            name = name_match.group("name").strip()
        else:
            # maybe query was like "department engineering" or just "engineering department"
            m = re.search(r"\b(hr|finance|engineering|marketing|engineering)\b", q)
            if m:
                name = m.group(0)

        result = get_departments_api(name=name, auth_key=auth_key)
        return rephrase_with_llm(result)

    return rephrase_with_llm("Sorry — I couldn't detect an action in your request. Try: 'get all male staff', 'give me 5 female users', 'list departments', or 'department engineering'.")

# --- Interactive loop ---
def main_loop():
    print("\n" + "="*50)
    print(" Simple API-Agent (no LangChain agent helpers required)")
    print(" Examples: 'give me all male staff', 'list departments', 'department engineering',")
    print(" To test an invalid key: include auth_key=BAD_KEY in your query.")
    print("="*50)
    while True:
        try:
            user_query = input("\nEnter your request (or 'exit'): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if not user_query:
            continue
        if user_query.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        out = parse_and_call(user_query)
        print("\n✅ Final Answer:")
        print(out)

if __name__ == "__main__":
    main_loop()
