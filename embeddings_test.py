# import the OpenAI client
from openai import OpenAI
# import the .env file loader
from dotenv import load_dotenv
# import NumPy for the maths
import numpy as np
# import os to read environment variables
import os

# load the values from .env
load_dotenv()

# create the API client with your URL and key
client = OpenAI(base_url=os.getenv("base_url"), api_key=os.getenv("api_key"))

# request one embedding for each input string
# embeddings = client.embeddings.create(
#     # choose the embedding model named in .env
#     model=os.getenv("embedding_model"),
#     # the texts to embed
#     input=["Hello world", "im swapnil"]
# # close the request
# )

# # get the first text's vector
# first = embeddings.data[0].embedding
# # get the second text's vector
# second = embeddings.data[1].embedding

# define cosine similarity between two vectors
def similarity(a, b):
    # divide the dot product by both vector lengths
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# compare the two texts (higher means more similar)
# print(similarity(first, second))




#RAG
documents = []
folder = os.getenv("RAG_DOCUMENTS")
# doc -> content -> embeddings. list of dictionaries

for doc in os.listdir(folder):
    path = os.path.join(folder, doc)
    with open(path,"r",encoding = "utf-8") as pointer:
        documents.append({"name":doc, "text": pointer.read()})

#print(documents)
#get embeddings

for doc in documents:
    doc["embeddings"] = client.embeddings.create(
    model=os.getenv("embedding_model"),
    input=doc["text"]
)
    #print(doc["embeddings"])

query = input("Enter user query")
