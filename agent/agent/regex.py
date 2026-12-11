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
    ) -> bool:
    max_error = 1 if len(pattern) <= 5 else 2
    pattern = normalize(pattern)
    pattern = f'^({regex.escape(pattern)}){{e<={max_error}}}$'

    text = normalize(text)
    text = regex.findall(r'\b\w+\b', text)
    for word in text:
        if regex.search(pattern, word):
            return True
    return False

async def regex_search(
        text: str,
        language: Languages = default_language,
    ) -> list[str]:
    pkmn = await qdrant.scroll(
        collection_name = "name_" + language,
        limit=10000,
        with_payload=True,
        with_vectors=False
    )
    pkmn = pkmn[0]
    pkmn = [p for pk in pkmn if fuzzy_match(p := pk.payload["name"], text)]
    return pkmn
