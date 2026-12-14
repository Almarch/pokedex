from .swissknife import typed_gen
from pydantic import BaseModel
from typing import Literal
from .config import Languages

class Gate(BaseModel):
    language: Languages | Literal["other"]
    is_about_pokemon: bool

async def gate(
    conversation: str,
) -> tuple[dict, dict]:

    prompt = f"""
### INSTRUCTIONS

You are an assistant analyzing a conversation.
You must generate only a valid JSON object with exactly the following fields:
- language
- is_about_pokemon

Output only JSON. No explanations, no extra text.

The JSON format must be, for instance:

{{
  "language": "en",
  "is_about_pokemon": true
}}

### CRITICAL PRIORITY

The last user message is the primary source of information.

- All outputs must be based primarily on the last message.
- Earlier messages are provided only to resolve ambiguity or references.
- If the topic changed in the last message, ignore previous topics entirely.

### TASKS

#### Task 1: Language identification

Identify the language of the LAST user message:
- "fr" for French
- "de" for German
- "es" for Spanish
- "it" for Italian
- "en" for English
- "other" otherwise

#### Task 2: Pokémon topic detection

Determine whether the LAST user message is about Pokémon:
- Set "is_about_pokemon" to true only if the last message is about Pokémon.
- If the user changed topic in the last message, set it to false.
- If unsure, output false.

### INPUT

{conversation}

### OUTPUT

"""
    return await typed_gen(prompt, Gate)
