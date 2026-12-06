from google import genai
from dotenv import load_dotenv
import os
import requests
from pydantic import BaseModel,Field
from typing import Optional

load_dotenv()

client = genai.Client( api_key=os.getenv("GEMINI_API_KEY"))

chat = client.chats.create(model="gemini-3.1-flash-lite")

def get_weather(city: str):
    url = f"https://wttr.in/{city.lower()}?format=3"

    response = requests.get(url)

    if response.status_code == 200:
        return f"The weather in {response.text}"

    return "Something went wrong"


def main():
    user_query = input("You: ")

    response = chat.send_message(user_query)

    print(f"🤖: {response.text}")

main()
