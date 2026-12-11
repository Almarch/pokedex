from qdrant_client.models import Filter, FieldCondition, MatchValue
from .qdrant import qdrant
from .swissknife import embed
from .config import Languages, default_language

async def vector_search(
        queries: list[str],
        language: Languages = default_language,
        n: int = 10
    ) -> list[dict]:

    # all queries are embedded in a single call, then each one retrieves its n nearest documents
    docs = []
    for vector in await embed(queries, language):
        points = await qdrant.query_points(
            collection_name= f"description_{language}",
            query = vector.tolist(),
            limit = n
        )
        docs.extend({**point.payload, "qdrant_id": point.id} for point in points.points)
    return docs

async def name_search(
        names: list[str],
        language: Languages = default_language,
    ) -> list[dict]:

    docs, _ = await qdrant.scroll(
        collection_name=f"description_{language}",
        scroll_filter=Filter(
            should=[
                FieldCondition(
                    key="name",
                    match=MatchValue(value=name)
                )
                for name in names
            ]
        ),
        limit=10000,
        with_payload=True,
        with_vectors=False
    )
    docs = [{**point.payload, "qdrant_id": point.id} for point in docs]
    return docs

def pokemon_synthese(
        data: dict,
        language: Languages = default_language,
    ) -> str:
    templates = {
        "en": "{name} is a {genus}. {description}",
        "fr": "{name} est un {genus}. {description}",
        "es": "{name} es un {genus}. {description}",
        "it": "{name} è un {genus}. {description}",
        "de": "{name} ist ein {genus}. {description}"
    }
    
    template = templates[language]
    return template.format(**data)