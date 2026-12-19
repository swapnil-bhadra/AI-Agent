
from openai import OpenAI
import os
from dotenv import load_dotenv

from tools import tools as available_tools, run_tool
from Utilities.utilities import log
from streaming import getMessage

load_dotenv()

client = OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("api_key")
)

MAX_STEPS = int(os.getenv("MAX_STEPS", 5))

messages = [
    {
        "role": "system",
        "content": """
        You are an AI assistant.

        Keep answers concise.

        You have access to a knowledge base through the
        search_knowledge_base tool.

        Whenever a user asks about information contained
        in the knowledge base, retrieve relevant context
        before answering.

        Base your answers on the retrieved context.
        If the retrieved context does not contain the answer,
        explicitly state that you couldn't find the information.

        Do not invent information from the knowledge base.
        """
    }
]

while True:

    question = input("\nAsk your question: ")

    if question.lower() in ["exit", "quit"]:
        break

    messages.append({
        "role": "user",
        "content": question
    })

    full_response = ""

    for _ in range(MAX_STEPS):

        full_response, tool_calls = getMessage(messages)

        if not tool_calls:
            break

        # Convert dictionary of tool-call objects into
        # JSON-serializable dictionaries.
        serialized_tool_calls = [
            {
                "id": tool.id,
                "type": "function",
                "function": {
                    "name": tool.function.name,
                    "arguments": tool.function.arguments
                }
            }
            for tool in tool_calls.values()
        ]

        # Append assistant tool-call message.
        messages.append({
            "role": "assistant",
            "content": full_response,
            "tool_calls": serialized_tool_calls
        })

        # Execute each tool.
        for tool_index, tool in tool_calls.items():

            log(f"Executing tool: {tool.function.name}")

            result = run_tool(tool)

            messages.append({
                "role": "tool",
                "tool_call_id": tool.id,
                "content": str(result)
            })

    else:
        log("Maximum tool execution steps reached.")

    # Append final assistant response.
    messages.append({
        "role": "assistant",
        "content": full_response or ""
    })

    print("\nAI:", full_response or "")
