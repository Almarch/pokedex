from .config import config
from urllib.parse import urljoin
import json
import httpx

model = config["ollama"]["llm"]

async def pull() -> None:
    async with httpx.AsyncClient(timeout = None) as client:
        await client.post(
            urljoin(config["ollama"]["url"], "api/pull"),
            json= {
                "name": model,
            },
        )

async def post(
        endpoint: str,
        body: dict,
    ) -> dict:
    async with httpx.AsyncClient(timeout = None) as client:
        response = await client.post(
            urljoin(config["ollama"]["url"], endpoint),
            json = {"model": model, **body},
        )
    return response.json()

async def typed_gen(
        prompt: str,
        format: type,
    ) -> tuple[dict, dict]:
    # Returns the parsed output and the raw Ollama response (for its metrics)
    response = await post("api/generate", {
        "prompt": prompt,
        "format": format.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0},
    })
    return json.loads(response["response"]), response

async def chat(
        messages: list[dict],
        tools: list[dict],
    ) -> dict:
    return await post("api/chat", {
        "messages": messages,
        "tools": tools,
        "stream": False,
    })

async def chat_stream(
        messages: list[dict],
    ):
    # Yields the raw NDJSON lines of the Ollama stream
    async with httpx.AsyncClient(timeout = None) as client:
        async with client.stream(
            "POST",
            urljoin(config["ollama"]["url"], "api/chat"),
            json = {
                "model": model,
                "messages": messages,
                "stream": True,
                "think": False,
            },
        ) as response:
            async for line in response.aiter_lines():
                if line:
                    yield line
