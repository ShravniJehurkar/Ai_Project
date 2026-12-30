
import os
import json
from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict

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


# Structure it using Pydantic
class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    email: str
    issue: str


# Generate JSON schema
schema = Ticket.model_json_schema()



# System prompt
system_prompt = f"""
Extract the personal information from the ticket strictly
based on this schema and give a JSON output.

{json.dumps(schema, indent=2)}

Return only the JSON object.
"""

# System message
message_system: ChatCompletionMessageParam = {
    "role": "system",
    "content": system_prompt
}

# Customer ticket
text = """
Hello, my name is Pratyush.
Yesterday I broke up with my girlfriend Sheetal.
I have an iPhone which is not working at all.
My address is Delhi.
My email is abc@gmail.com.
My contact number is 82134.
"""

# User prompt
prompt = f"""
This is a customer ticket.
Please extract the personal information from this.

{text}

Extract the name, email and issue.
"""

# User message
message: ChatCompletionMessageParam = {
    "role": role,
    "content": prompt
}

# Store messages
messages: list[ChatCompletionMessageParam] = [
    message_system,
    message
]

# Generate response
response = client.chat.completions.create(
    model=model,
    messages=messages,
    response_format={"type": "json_object"},
    temperature=0.2
)
# Extract response
answer = response.choices[0].message.content

if answer is None:
    raise ValueError("Model returned an empty response")

# Read JSON response
raw_json = answer
data_file = json.loads(raw_json)

# Convert dictionary into Pydantic object
ticket = Ticket(**data_file)

# Print extracted information
print("Extracted Customer Information:")
print("Name:", ticket.name)
print("Email:", ticket.email)
print("Issue:", ticket.issue)
