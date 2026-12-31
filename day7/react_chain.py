
import os
import re
import ast
import operator
from time import sleep

from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam


# GROQ SETUP

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai!")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


# TOOLS

def get_product_price(product: str) -> int:

    if product == "iPhone 17":
        return 1000

    elif product == "iPhone 15":
        return 500

    else:
        return 0


def calculator(expression: str):

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    try:
        tree = ast.parse(expression, mode="eval")

        def evaluate(node):

            if isinstance(node, ast.Expression):
                return evaluate(node.body)

            if isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float)):
                    return node.value

                raise ValueError("Invalid number")

            if isinstance(node, ast.BinOp):

                operation = allowed_operators.get(type(node.op))

                if operation is None:
                    raise ValueError("Unsupported operation")

                return operation(
                    evaluate(node.left),
                    evaluate(node.right)
                )

            if isinstance(node, ast.UnaryOp):

                if isinstance(node.op, ast.USub):
                    return -evaluate(node.operand)

                if isinstance(node.op, ast.UAdd):
                    return evaluate(node.operand)

            raise ValueError("Invalid expression")

        return evaluate(tree)

    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return "calc error!"


tools = {
    "get_product_price": get_product_price,
    "calculator": calculator
}


# SYSTEM PROMPT

system_prompt = """
You are a shopping assistant using the ReAct framework.

Available tools:

1. get_product_price(product)
2. calculator(expression)

STRICT RULES:

1. Never invent product prices.
2. Always use get_product_price when a product price is requested.
3. Always use calculator for mathematical calculations.
4. Never calculate manually.
5. Never claim a tool was called unless you generated an Action.
6. Call only ONE tool at a time.
7. Wait for the Observation before choosing the next action.
8. Do not give a final answer until all required tools have been called.

FORMAT:

Thought: Explain the next step.

Action: get_product_price("iPhone 17")

OR

Action: calculator("5000 - 1000")

When all tasks are complete:

Final Answer: Give the result.

IMPORTANT:
When a tool is needed, you MUST generate an Action.
Do not skip directly to the Final Answer.
"""


# AGENT

def run_agent(question: str):

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for step in range(5):

        print("\n------------------")
        print("STEP", step + 1)

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0
        )

        answer = response.choices[0].message.content

        if answer is None:
            raise ValueError("Model returned an empty response!")

        print(answer)

        # Check if agent has finished
        if "Final Answer:" in answer:

            print("\nAgent completed successfully.")
            return

        # Extract action
        match = re.search(
            r'Action:\s*(get_product_price|calculator)\("([^"]*)"\)',
            answer
        )

        # Retry if no valid action
        if not match:

            print("\nNo valid action found. Asking agent to retry.")

            messages.append({
                "role": "assistant",
                "content": answer
            })

            messages.append({
                "role": "user",
                "content": (
                    "You did not call a tool. "
                    "Do not claim that a tool was used. "
                    "Generate exactly one valid Action using "
                    "one of the available tools."
                )
            })

            continue

        tool_name = match.group(1)
        tool_input = match.group(2)

        # Execute tool
        tool = tools[tool_name]

        observation = tool(tool_input)

        print("\nObservation:", observation)

        # Add assistant response to conversation
        messages.append({
            "role": "assistant",
            "content": answer
        })

        # Return tool result to agent
        messages.append({
            "role": "user",
            "content": f"Observation: {observation}"
        })

        sleep(2)

    print("\nAgent stopped: maximum steps reached.")


# USER QUESTION

prompt = """
I have 5000 rupees.

What is the price of an iPhone 17?
How much money will I have left after buying it?

Use the available tools.
"""

run_agent(prompt)
