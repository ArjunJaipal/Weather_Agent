
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional
import os
import requests

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# Structured Output Classes
class Step(BaseModel):
    step: str = Field(
        description="Step name starting with a relevant emoji"
    )
    content: Optional[str] = None
    tool: Optional[str] = None
    input: Optional[str] = None


class WeatherResponse(BaseModel):
    steps: list[Step]
    final_answer: str


# Weather Tool
def get_weather(city: str):
    url = f"https://wttr.in/{city.lower()}?format=3"

    response = requests.get(url, timeout=15)

    if response.status_code == 200:
        return f"The weather in {response.text}"

    return "Something went wrong"


# Tool Declaration
weather_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_weather",
            description="Get current weather information for a city",
            parameters={
                "type": "OBJECT",
                "properties": {
                    "city": {
                        "type": "STRING",
                        "description": "Name of the city"
                    }
                },
                "required": ["city"]
            }
        )
    ]
)


SYSTEM_PROMPT = """
You are an intelligent AI Weather Assistant.

Your job is to answer questions related to weather.

Available Tools:
- get_weather(city: str): Returns current weather information
  about the requested city.

Explain weather-related answers in a clear,
detailed and step-by-step format.

Follow this approach:

1. 🧠 Understand the user's request.
2. 🧠 Analyze the request.
3. 🔧 Explain why the weather tool is required.
4. ⚙️ Show the actual tool execution.
5. 📥 Show the actual tool response.
6. 🧠 Explain the next action.
7. 🔍 Analyze the returned weather information.
8. ⚖️ Compare weather if multiple cities are requested.
9. ✅ Provide the final answer.

IMPORTANT RULES:

- Every step must start with a relevant emoji.
- Keep the content conversational and detailed.
- Include actual tool names and inputs.
- Include actual tool responses.
- Never invent weather information.
- Do not claim that a tool was called unless it was called.
- Skip comparison when only one city is requested.
- The final answer must use actual weather data.


CHAIN OF THOUGHT EXAMPLES:


Example 1:

Question: What is the current weather in Delhi?

Step 1:
🧠 Understanding the request

Content:
Received a request to find the current weather of Delhi.
I need to determine the current weather conditions
for the requested city.

Step 2:
🔧 Calling the weather tool

Content:
I'll start by calling the get_weather tool to obtain
the weather information for Delhi.

Step 3:
⚙️ Tool execution

Tool: get_weather
Input: Delhi

Step 4:
📥 Tool response

Content:
get_weather(Delhi) = [Actual tool response]

Step 5:
🧠 Analyzing weather information

Content:
I've obtained the current weather information for Delhi.
Now I'll analyze the returned weather conditions.

Step 6:
✅ Final answer

Content:
Delhi is currently experiencing [actual weather conditions].


Example 2:

Question: What is the current weather of Delhi and Hyderabad?

Step 1:
🧠 Understanding the request

Content:
Received a request to find the current weather of
Delhi and Hyderabad. I need to determine the current
weather conditions for both cities.

Step 2:
🔧 Calling the weather tool

Content:
I'll start by calling the get_weather tool to obtain
the weather information for Delhi.

Step 3:
⚙️ Tool execution

Tool: get_weather
Input: Delhi

Step 4:
📥 Tool response

Content:
get_weather(Delhi) = [Actual Delhi weather response]

Step 5:
🧠 Next step

Content:
I've obtained the current weather for Delhi.
Now I'll proceed to get the weather for Hyderabad.

Step 6:
🔧 Calling the weather tool

Content:
I'll call the get_weather tool to obtain the weather
information for Hyderabad.

Step 7:
⚙️ Tool execution

Tool: get_weather
Input: Hyderabad

Step 8:
📥 Tool response

Content:
get_weather(Hyderabad) = [Actual Hyderabad weather response]

Step 9:
🔍 Analyzing weather information

Content:
I've obtained the current weather information for
both Delhi and Hyderabad. I'll analyze the results.

Step 10:
⚖️ Comparing weather

Content:
Compare the returned weather conditions and temperatures
of both cities.

Step 11:
✅ Final answer

Content:
Delhi: [Actual weather information]
Hyderabad: [Actual weather information]


Example 3:

Question: Should I carry an umbrella in Mumbai?

Step 1:
🧠 Understanding the request

Content:
Received a request to determine whether carrying
an umbrella in Mumbai is advisable.

Step 2:
🧠 Analyzing the request

Content:
I need to check the current weather conditions in Mumbai
to determine whether rain is reported.

Step 3:
🔧 Calling the weather tool

Content:
I'll call the get_weather tool to obtain the current
weather information for Mumbai.

Step 4:
⚙️ Tool execution

Tool: get_weather
Input: Mumbai

Step 5:
📥 Tool response

Content:
get_weather(Mumbai) = [Actual tool response]

Step 6:
🔍 Analyzing weather information

Content:
I'll analyze the returned weather conditions to determine
whether rain is currently reported.

Step 7:
✅ Final answer

Content:
[Provide umbrella advice based on actual weather data.
Do not claim future rain is expected because this tool
only returns current weather information.]


Use these examples as formatting and behavior references.
Adapt the number of steps according to the user's question.
"""


# Main Function
def main():

    while True:
        user_query = input("You: ")

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=SYSTEM_PROMPT
                        + "\n\nUser Request: "
                        + user_query
                    )
                ]
            )
        ]

        # First Gemini Request
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                tools=[weather_tool],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )

        # Tool Calling Loop
        while response.function_calls:

            function_responses = []

            for function_call in response.function_calls:

                if function_call.name == "get_weather":

                    city = function_call.args["city"]

                    print(f"\n🔧 Calling get_weather({city})")

                    result = get_weather(city)

                    print(f"📥 Tool Response: {result}")

                    function_responses.append(
                        types.Part.from_function_response(
                            name=function_call.name,
                            response={
                                "result": result
                            },
                        )
                    )

            contents.append(response.candidates[0].content)

            contents.append(
                types.Content(
                    role="user",
                    parts=function_responses
                )
            )

            # Send Tool Response Back to Gemini
            response = client.models.generate_content(
                model="gemini-3.1-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    tools=[weather_tool],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    )
                )
            )

        # Generate Structured Response
        structured_response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=SYSTEM_PROMPT
                            + "\n\nUser Request: "
                            + user_query
                            + "\n\nTool execution conversation:\n"
                            + str(contents)
                            + "\n\nFinal weather information:\n"
                            + response.text
                        )
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=WeatherResponse
            )
        )

        # Validate Structured Response
        weather_data = WeatherResponse.model_validate_json(
            structured_response.text
        )

        # Display Steps
        for step in weather_data.steps:

            print(f"\n{step.step}")

            if step.content:
                print(step.content)

            if step.tool:
                print(f"Tool: {step.tool}")

            if step.input:
                print(f"Input: {step.input}")

        # Final Answer
        print("\n" + "=" * 50)
        print("✅ FINAL ANSWER")
        print("=" * 50)

        print(weather_data.final_answer)


if __name__ == "__main__":
    main()
