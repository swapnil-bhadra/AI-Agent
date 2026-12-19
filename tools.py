from datetime import datetime
import requests
import json
from Utilities.utilities import log
from embeddings_test import search
def get_current_time():
    return datetime.now()

def get_ronswanson_joke():
    url = f"https://ron-swanson-quotes.herokuapp.com/v2/quotes"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response

def get_ipaddresses_country(ip):
    url = f"https://api.country.is/{ip}"
    response = requests.get(url, timeout = 15)
    return response.json()["country"]

def search_knowledge_base(query):

    print("\n========== RAG DEBUG ==========")
    print("Query received:", query)

    try:
        results = search(query, top_k=2)

        # print("Results received:", len(results))
        # print("Raw results:", results)

        blocks = []

        for r in results:

            # print("Score:", r.get("score"))
            # print("Source:", r.get("source"))
            # print("Chunk ID:", r.get("chunk_id"))
            # print("Text:", r.get("text", "")[:300])

            header = f"[{r['source']} #{r['chunk_id']}]"
            blocks.append(f"{header}\n{r['text']}")

        if not blocks:
            return "No relevant documents were found."

        return "\n\n".join(blocks)

    except Exception as e:
        print("RAG ERROR:", repr(e))
        raise


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "get the current time of the system",
            "parameters": {"type": "object","properties": {}},
            "strict": True,
        },
    },
    {
            "type": "function",
            "function": {
                "name": "get_ronswanson_joke",
                "description": "get a ron swanson joke",
                "parameters": {"type": "object","properties": {}},
                "strict": True,
            },
    },
    {
                "type": "function",
                "function": {
                    "name": "get_ipaddresses_country",
                    "description": "get the country from any ip address",
                    "parameters": {"type": "object","properties": {
                        "ip":{
                            "type": "string",
                            "description" : "ip address of the user"
                        }
                    },
                    "required" : ["ip"]
                    },
                    "strict": True,
                },
    },
    {
                    "type": "function",
                    "function": {
                        "name": "search_knowledge_base",
                        "description": "Search the internal knowledge base using semantic vector "
            "search. Use this tool whenever the user asks questions "
            "about information contained in the uploaded documents "
            "or internal knowledge base.",
                        "parameters": {"type": "object","properties": {
                            "query":{
                                "type": "string",
                                "description" : "the query of the user"
                            }
                        },
                        "required" : ["query"]
                        },
                        "strict": True,
                    },
        }
]

function_mapping = {
    "get_current_time" : get_current_time,
    "get_ronswanson_joke": get_ronswanson_joke,
    "get_ipaddresses_country": get_ipaddresses_country,
    "search_knowledge_base": search_knowledge_base
}

def run_tool(tool_call):
    # print(tool_call)
    func_name = tool_call.function.name
    func_args = tool_call.function.arguments
    
    try:
        fn = function_mapping[func_name]
        res = fn(**json.loads(func_args))
        log(f"Tool called: {tool_call.function.name}")
                
    
    except Exception as e:
        res = f"error while {func_name} : {e}"

    return res