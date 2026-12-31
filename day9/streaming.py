import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam
#Streaming is used for humans i.e it loads the things one by one
#so that humans don't have to wait for long until the process is completed
# Example: Chatgpt 
load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai")

client=Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"
prompt = "Explain how internet works."
message: ChatCompletionMessageParam = {
    "role": "user",
    "content": prompt
}

messages: list[ChatCompletionMessageParam] = [message]
# response1=client.chat.completions.create(model=model, messages=messages)
# # print(response1)
# answer=response1.choices[0].message.content
# print(answer)


stream=client.chat.completions.create(model=model, messages=messages,stream=True)

for chunk in stream:
    content = chunk.choices[0].delta.content
    if content:
       print(content, end="", flush=True)