from openai import OpenAI
import os 
from dotenv import load_dotenv
from tools import tools, run_tool
import json
from Utilities.utilities import log
import streaming_tools
from streaming import getMessage

load_dotenv()

client = OpenAI(base_url=os.getenv("base_url"), api_key = os.getenv("api_key"))
messages = []
messages.append({"role" : "system","content" : "act like a AI assistant and answer in as less words as possible. do not use tools unless necessary."})


MAX_STEPS = int(os.getenv("MAX_STEPS"))

while(True):

    question = input("Ask your question: ")
    messages.append({"role" : "user","content" : question})
    full_response = ""

    for _ in range(MAX_STEPS):

        full_response, tools = getMessage(messages)

        #print(full_response)
        if not tools:
            break

        if tools:
            messages.append({"role": "assistant", "content": full_response, "tool_calls":tools})
        
        for tool_call in tools:
            log(tool_call)
            result = run_tool(tool_call)
            messages.append({"role":"tool", "tool_call_id":tool_call.id, "content":str(result)})

    messages.append({"role":"assistant", "content":full_response})
    print("AI: ",(full_response or ""))
