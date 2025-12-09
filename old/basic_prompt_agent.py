import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Set your Gemini API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyDN-1JNsHYAxOT0UfIarvqdxUGQsxLjw6M"

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # or another available Gemini model
    temperature=0.7,
)

print("Type 'quit' or 'exit' to end.")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit"]:
        break

    message = HumanMessage(content=user_input)
    response = llm.invoke([message])
    print("AI:", response.content)
