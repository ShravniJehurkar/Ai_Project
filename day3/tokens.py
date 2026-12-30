
import os
from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam

# Load environment variables
load_dotenv()

# Get API key
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai!")

# Initialize Groq client
client = Groq(api_key=my_api_key)

# Define model
model = "openai/gpt-oss-120b"
role = "user"

# Define 3 prompts
prompt1 = "Hi!"
prompt2 = "Explain time travel in Detail but under 100 words"
prompt3 = "Write a 1000 word essay on Machine learning"

prompts = [prompt1, prompt2, prompt3]

# Iterate through prompts
for prompt in prompts:

    # Create message
    message: ChatCompletionMessageParam = {
        "role": role,
        "content": prompt
    }

    # Store messages
    messages: list[ChatCompletionMessageParam] = [message]

    # Generate response
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_completion_tokens=5000
    )

    # Get token usage
    usage = response.usage

    if usage is None:
        raise ValueError("Token usage information unavailable")

    # Print token information
    print(
        f"Prompt: {prompt} --> "
        f"your tokens: {usage.prompt_tokens} "
        f"completion_tokens: {usage.completion_tokens} "
        f"total tokens: {usage.total_tokens} "
        f"Finish Reason: {response.choices[0].finish_reason}"
    )
