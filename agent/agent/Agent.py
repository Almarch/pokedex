from .instructions import sorry, format_docs
from .summarize import summarize
from .retrieve import name_search, vector_search, pokemon_synthese
from .regex import regex_search
from .swissknife import check_regex, rerank
import pandas as pd

class Agent():
    def __init__(
            self,
            body: dict
        ):
        self.body = body

    async def process(self):
        instructions = await self.get_instructions()
        system_message = {
            "role": "system",
            "content": instructions
        }
        self.body["messages"].insert(0, system_message)
        return self.body

    async def get_instructions(
            self
        ) -> str:

        messages = self.body["messages"]

        # Get the summary and language of the conversation
        summary = await summarize(messages)
        (
            summary,
            elements,
            language,
            is_about_pokemon
        ) = summary.values()

        print("Summary:", summary)
        print("Elements:", elements)
        print("Language:", language)
        print("Is about Pokémon:", is_about_pokemon)
        
        if not is_about_pokemon:
            return(sorry("not_about_pokemon"))

        if language == "other":
            return(sorry("other_language"))

        conversation = "\n".join(
            f"{msg['role']}: {msg['content']}" for msg in messages
        )

        # find explicitely named pokémons
        mentioned_pokemons = await regex_search(
            "\n".join(msg["content"] for msg in messages),
            language,
        )

        print("Pokémons identified with regex:", mentioned_pokemons)

        if len(mentioned_pokemons) > 0:
            scores = await check_regex(conversation, mentioned_pokemons)
            mentioned_pokemons = [
                p for p, score in zip(mentioned_pokemons, scores) if score > 0
            ]

        print("Truly mentioned Pokémons:", mentioned_pokemons)
        
        # Retrieve relevant documents
        dv = pd.DataFrame(await vector_search(elements + [summary], language))
        dv["source"] = "vector"

        # doc formationg
        if len(mentioned_pokemons) > 0:
            info = await name_search(mentioned_pokemons, language)
            dn = pd.DataFrame(info)
            dn["source"] = "regex"
            docs = pd.concat([dv, dn], ignore_index=True)
        else:
            docs = dv
        
        docs = docs.drop_duplicates(subset=["qdrant_id"])
        docs.reset_index(drop=True, inplace=True)
        print(docs.value_counts("name"))

        docs["synthese"] = [
            pokemon_synthese(
                row.to_dict(),
                language
            ) for _, row in docs.iterrows()
        ]

        # Rerank documents: keep all relevant ones (score > 0) if there are
        # at least n_target_docs of them, the n_target_docs best ones otherwise
        n_target_docs = 5
        docs["rank"] = await rerank(conversation, docs["synthese"].to_list())
        if (docs["rank"] > 0).sum() >= n_target_docs:
            docs = docs[docs["rank"] > 0]
        else:
            docs = docs.sort_values(by="rank", ascending=False).head(n_target_docs)
        docs = docs["synthese"].to_list()
        
        docs = "\n\n".join(f"- {doc}" for doc in docs)
        print(docs)

        return format_docs(docs)

    