
import os
from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai yrr")

client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-120b"

message_system: ChatCompletionMessageParam = {
    "role": "system",
    "content": "You are a brand manager who suggests name for my food company. Name should be one word only and suggest only 1 name"
}

message_user: ChatCompletionMessageParam = {
    "role": "user",
    "content": ""
}

# Conversation messages
messages: list[ChatCompletionMessageParam] = [
    message_system,
    message_user
]

# API call(temperature is kinda the accurary it should only range rom 0 to 2 for correct answers)
response = client.chat.completions.create(
    model=model,
    messages=messages,
    temperature= 1
)

print("################################################")

answer = response.choices[0].message.content
print(answer)
