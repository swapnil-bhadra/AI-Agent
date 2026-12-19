
import os

from openai import OpenAI
from dotenv import load_dotenv
from types import SimpleNamespace

from tools import tools

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


def getMessage(messages):
    calls = {}

    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        tools = tools,
        stream=True,
    )

    full_response = ""

    for chunk in stream:
        if not chunk.choices:                     
            continue
        
        piece = chunk.choices[0].delta.content
        if piece:
            #print(piece, end="", flush=True) 
            full_response += piece

        delta = chunk.choices[0].delta
        for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                )
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    print(calls)

    return (full_response, calls) 