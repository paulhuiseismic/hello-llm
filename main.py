import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"), timeout=30)

response = client.responses.create(
    model=os.getenv("MODEL"),
    input="Please use one sentence to introduce yourself!"
)

print(f"{response.output[0].content[0].text}")
