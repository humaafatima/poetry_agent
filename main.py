from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool
from dotenv import load_dotenv
from agents.run import RunConfig
import os
import asyncio
import requests


load_dotenv()
gem_api_key = os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key=gem_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

lyrical_poetry_analyser = Agent(
    name="Lyrical_poetry_analyser",
    instructions="You have to identify whether the poetry user has written is lyrical or not.",
)

narrative_poetry_analyser = Agent(
    name="Narrative_poetry_analyser",
    instructions="You have to identify whether the poetry user has written is narrative or not.",
)

dramatic_poetry_analyser = Agent(
    name="Dramatic_poetry_analyser",
    instructions="You have to identify whether the poetry user has written is dramatic or not.",
)

poetry_analyser = Agent(
    name="Poetry Analyser",
    instructions=(
        "You are a poetry analyser. When a user sends you a poem, "
        "your job is to identify which type of poetry it is: lyrical, narrative, or dramatic. "
        "Do not greet — just analyze and respond clearly with the type of poetry and a short explanation."
    ),
    model = model,
    handoffs=[lyrical_poetry_analyser, narrative_poetry_analyser, dramatic_poetry_analyser],
)


print("Please enter your poetry stanza (type END to finish):")
lines = []
while True:
    line = input()
    if line.strip().upper() == "END":
        break
    lines.append(line)

user_poem = "\n".join(lines)


async def main():
    result = await Runner.run(
        poetry_analyser,
        input=[{"role": "user", "content": user_poem}],  
        run_config=config,
    )
    print("\n Result:", result.final_output)
    print("Last agent used:", result.last_agent.name)

if __name__ == "__main__":
    asyncio.run(main())