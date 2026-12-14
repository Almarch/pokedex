import unicodedata
import regex
from .qdrant import qdrant
from .config import Languages, default_language

def normalize(
        text: str
    ) -> str:
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')
    text = text.lower()
    return text

def fuzzy_match(
        pattern: str,
        text: str
    ) -> list[tuple[str, str]]:
    # The matched words, each with its sentence
    max_error = 1 if len(pattern) <= 5 else 2
    pattern = normalize(pattern)
    pattern = f'^({regex.escape(pattern)}){{e<={max_error}}}$'

    return [
        (word, sentence)
        for sentence in regex.split(r'(?<=[.!?])\s+|\n+', text)
        for word in regex.findall(r'\b\w+\b', sentence)
        if regex.search(pattern, normalize(word))
    ]

async def regex_search(
        text: str,
        language: Languages = default_language,
    ) -> list[tuple[str, str, str]]:
    # (name, matched word, sentence) for each match
    pkmn = await qdrant.scroll(
        collection_name = "name_" + language,
        limit=10000,
        with_payload=True,
        with_vectors=False
    )
    pkmn = pkmn[0]
    return [
        (pk.payload["name"], word, sentence)
        for pk in pkmn
        for word, sentence in fuzzy_match(pk.payload["name"], text)
    ]
