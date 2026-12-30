
import os
from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam

# Load environment variables from .env
load_dotenv()

# Get API key
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai yrr")

# Initialize Groq client
client = Groq(api_key=my_api_key)

# Define model
model = "openai/gpt-oss-120b"
role = "user"
prompt = "Do you know Padho with Pratyush"
# Store conversation messages
messages: list[ChatCompletionMessageParam] = [
    {
        "role": "user",
        "content": prompt
    }
]


response = client.chat.completions.create(model=model,messages=messages)

print("#######################################################################")
answer=response.choices[0].message.content
print(answer)