
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("api_key")
)

# Cosine similarity
def similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

# RAG: Load documents
documents = []
folder = os.getenv("RAG_DOCUMENTS")

for doc in os.listdir(folder):
    path = os.path.join(folder, doc)

    if not os.path.isfile(path):
        continue

    with open(path, "r", encoding="utf-8") as pointer:
        documents.append({
            "name": doc,
            "text": pointer.read()
        })

# Generate document embeddings
for doc in documents:
    response = client.embeddings.create(
        model=os.getenv("embedding_model"),
        input=doc["text"]
    )

    doc["embedding"] = response.data[0].embedding

# Get user query
query = input("Enter user query: ")

query_response = client.embeddings.create(
    model=os.getenv("embedding_model"),
    input=query
)

query_embedding = query_response.data[0].embedding

# Calculate similarity
dot_products = []

for doc in documents:
    score = similarity(
        query_embedding,
        doc["embedding"]
    )

    dot_products.append({
        "name": doc["name"],
        "similarity": score
    })

# Rank documents
dot_products.sort(
    key=lambda x: x["similarity"],
    reverse=True
)

# Display results
for doc in dot_products:
    print(f'{doc["name"]}: {doc["similarity"]:.4f}')
