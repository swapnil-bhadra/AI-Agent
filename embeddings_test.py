from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(base_url=os.getenv("base_url"), api_key = os.getenv("api_key"))

embeddings = client.embeddings.create(
  model= os.getenv("embedding_model"),
  input="Hello world"
)

print(embeddings)


