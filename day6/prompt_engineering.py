
import os
from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai!")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


def llm_ans(prompt: str) -> str:

    message: ChatCompletionMessageParam = {
        "role": "user",
        "content": prompt
    }

    messages: list[ChatCompletionMessageParam] = [message]

    response = client.chat.completions.create(
        model=model,
        messages=messages
    )

    ans = response.choices[0].message.content

    if ans is None:
        raise ValueError("Model returned an empty response!")

    return ans.strip()

bad_prompt = """
# ROLE:
You are a support assistant at a mobile/laptop company.

# TASK:
Classify the customer's issue into a category.

# CONSTRAINT:
Choose only one of these categories:
BILLING, TECHNICAL, RETURN, OTHER.

# OUTPUT FORMAT:
Return exactly one word in uppercase.

# EXAMPLE:
If a customer asks for a refund, the category is RETURN.

# FALLBACK:
If the complaint is unrelated to the given categories,
return OTHER.

# CUSTOMER COMPLAINT:
my laptop is not working.
"""

print(llm_ans(bad_prompt))
