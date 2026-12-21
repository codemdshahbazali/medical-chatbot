import langchain
from langchain_core import __version__ as core_version
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI

load_dotenv()

print(f"langchain version: {langchain.__version__}")
print(f"lanchain core version: {core_version}")

if os.getenv('GROQ_API_KEY'):
    print("GROQ_API_KEYs Key found")

llm = ChatOpenAI(
    base_url='https://api.siemens.com/llm/v1',
    model='qwen-3.6-27b',
    temperature=0
)

response = llm.invoke("What is langchain in 2 sentences. Tell me in a fun way")
print(response.content)