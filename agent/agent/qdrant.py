from qdrant_client import AsyncQdrantClient
from .config import config, Languages, default_language
import numpy as np

qdrant = AsyncQdrantClient(url = config["qdrant"]["url"])

means = {}

async def get_mean(
        language: Languages = default_language,
    ) -> np.ndarray:
    # The mean vector of a collection is stored as the single point of mean_{language}
    if language not in means:
        point = await qdrant.retrieve(
            collection_name = f"mean_{language}",
            ids = [0],
            with_vectors = True,
        )
        means[language] = np.array(point[0].vector)
    return means[language]
