from .config import config, Languages, default_language
from .qdrant import get_mean
import numpy as np
import httpx

async def post(
        endpoint: str,
        body: dict,
    ) -> dict:
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{config['swissknife']['url']}/{endpoint}",
            json = body,
            timeout = None,
        )
    return response.json()

async def embed(
        texts: list[str],
        language: Languages = default_language,
        scaled: bool = True,
    ) -> np.ndarray:
    # Scaled vectors are centered on the mean vector of the language
    # collection and projected on the unit sphere.
    if not scaled:
        return np.array((await post("embed", {"texts": texts}))["vectors"])
    centered = await embed(texts, scaled = False) - await get_mean(language)
    return centered / np.linalg.norm(centered, axis = 1, keepdims = True)

async def typed_gen(
        prompt: str,
        format: type,
    ) -> tuple[dict, dict]:
    # Returns the parsed output and the raw response (for its metrics)
    response = await post("typed_gen", {"prompt": prompt, "json_schema": format.model_json_schema()})
    return response["output"], response

async def rerank(
        conversation: str,
        candidates: list[str],
    ) -> list[float]:
    return (await post("rerank", {"conversation": conversation, "candidates": candidates}))["scores"]

async def check_regex(
        hits: list[tuple[str, str, str]],
    ) -> list[float]:
    hits = [{"name": name, "word": word, "sentence": sentence} for name, word, sentence in hits]
    return (await post("check_regex", {"hits": hits}))["scores"]

async def check_claims(
        documentation: str,
        candidates: list[str],
    ) -> list[float]:
    return (await post("check_claims", {"documentation": documentation, "candidates": candidates}))["scores"]
