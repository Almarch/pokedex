from .instructions import sorry, agent_system, answer
from .gate import gate
from .retrieve import name_search, vector_search, pokemon_synthese
from .regex import regex_search
from .swissknife import check_regex, rerank, check_claims
from .ollama import model, chat, chat_stream
from .config import config
from datetime import datetime, timezone
import logging
import json
import os
import time

logger = logging.getLogger("ollama-agent")

tools = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the Pokédex documents. Returns relevant documents from a query, for instance: A Pokémon with a mysterious seed on its back.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A clear sentence describing what is searched, in the language of the conversation."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Get the relevant documents about one Pokémon, from its exact name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The exact name of the Pokémon, in the language of the conversation."},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "feed",
            "description": "Let the user know the progress with a short note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "info": {"type": "string", "description": "The progress note, in the language of the conversation."},
                },
                "required": ["info"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_claims",
            "description": "Submit the claims that answer the user's request. Each claim is checked against the documents it cites.",
            "parameters": {
                "type": "object",
                "properties": {
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "claim": {"type": "string", "description": "One fact, with the Pokémon's name written explicitly."},
                                "sources": {"type": "array", "items": {"type": "integer"}, "description": "Ids of the documents supporting the claim."},
                            },
                            "required": ["claim", "sources"],
                        },
                    },
                },
                "required": ["claims"],
            },
        },
    },
]

def metrics(response: dict) -> dict:
    # Ollama durations are in nanoseconds
    return {
        key: response.get(key, 0) / 1e9 if key.endswith("duration") else response.get(key)
        for key in ["prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "load_duration", "total_duration"]
    }

def chunk(content: str) -> bytes:
    # A stream line mimicking Ollama's /api/chat
    return (json.dumps({
        "model": model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "message": {"role": "assistant", "content": content},
        "done": False,
    }) + "\n").encode("utf-8")

class Agent():
    def __init__(
            self,
            body: dict,
            request_id: str,
        ):
        self.messages = body["messages"]
        self.conversation = "\n".join(f"{msg['role']}: {msg['content']}" for msg in self.messages)
        self.request_id = request_id
        self.last_event = time.time()
        self.events = []
        self.docs = {}  # short id -> document text
        self.ids = {}   # qdrant id -> short id
        self.qdrant_ids = {}  # short id -> qdrant id, for the logs
        self.claims = []

    def trace(
            self,
            step: str,
            **data
        ) -> None:
        now = time.time()
        since_previous = round(now - self.last_event, 3)
        self.last_event = now
        self.events.append({
            "timestamp": datetime.now().isoformat(),
            "since_previous": since_previous,
            "step": step,
            **data,
        })
        # Rewritten at each event, so that the trace stays readable if the request fails
        with open(os.path.join(config["logs"]["path"], f"{self.request_id}_trace.json"), "w") as f:
            json.dump(self.events, f, indent = 2, ensure_ascii = False)
        logger.info(f"TRACE {self.request_id}: {step} (+{since_previous}s)")

    def add(
            self,
            docs: list[dict]
        ) -> list[int]:
        # Registers documents under short ids, deduplicated across the session
        for doc in docs:
            if doc["qdrant_id"] not in self.ids:
                self.ids[doc["qdrant_id"]] = len(self.ids) + 1
                self.qdrant_ids[self.ids[doc["qdrant_id"]]] = doc["qdrant_id"]
                self.docs[self.ids[doc["qdrant_id"]]] = pokemon_synthese(doc, self.language)
        return [self.ids[doc["qdrant_id"]] for doc in docs]

    def listing(
            self,
            ids: list[int]
        ) -> str:
        return "\n".join(f"[{i}] {self.docs[i]}" for i in ids)

    async def run(self):
        yield chunk("<think>\n")

        result, response = await gate(self.conversation)
        self.language = result["language"]
        self.trace("gate", **result, tokens = response["tokens"], duration = response["duration"])

        if not result["is_about_pokemon"]:
            messages = [{"role": "system", "content": sorry("not_about_pokemon")}] + self.messages
        elif self.language == "other":
            messages = [{"role": "system", "content": sorry("other_language")}] + self.messages
        else:
            async for status in self.research():
                yield chunk(status)
            last_question = [msg for msg in self.messages if msg["role"] == "user"][-1]
            messages = [{"role": "system", "content": answer(self.claims)}, last_question]

        yield chunk("</think>\n\n")

        # Final answer in a clean context, streamed back as is
        content = ""
        async for line in chat_stream(messages):
            yield (line + "\n").encode("utf-8")
            response = json.loads(line)
            content += response["message"].get("content", "")
        self.trace("final", messages = messages, content = content, **metrics(response))

    async def research(self):
        # Pokémon explicitly mentioned: regex hits double-checked by swissknife
        hits = await regex_search("\n".join(msg["content"] for msg in self.messages), self.language)
        scores = await check_regex(hits) if hits else []
        mentioned = list(dict.fromkeys(name for (name, _, _), score in zip(hits, scores) if score > 0))
        ids = self.add(await name_search(mentioned, self.language)) if mentioned else []
        self.trace(
            "regex",
            hits = [
                {
                    "name": name, "word": word, "sentence": sentence,
                    "score": score, "mentioned": score > 0
                } for (name, word, sentence), score in zip(hits, scores)
            ],
            documents =[
                {
                    "id": i,
                    "qdrant_id": self.qdrant_ids[i],
                    "text": self.docs[i]
                } for i in ids
            ],
        )
        yield f"🔎 {len(mentioned)} Pokémon mentioned\n\n"

        context = f"Language of the conversation: {self.language}\n\nConversation:\n{self.conversation}"
        if ids:
            context += "\n\nDocuments about the Pokémon mentioned in the conversation:\n" + self.listing(ids)

        # The history is append-only, so that Ollama reuses its KV cache between turns
        messages = [
            {"role": "system", "content": agent_system()},
            {"role": "user", "content": context},
        ]
        functions = {"search": self.search, "lookup": self.lookup, "feed": self.feed, "submit_claims": self.submit_claims}
        while True:
            response = await chat(messages, tools)
            # Ollama drops the turns whose tool calls it fails to parse: the same turn is sampled again
            if "message" not in response:
                self.trace("ollama_error", error = response.get("error"))
                continue
            message = response["message"]
            messages.append(message)
            self.trace(
                "agent_turn",
                thinking = message.get("thinking"),
                content = message.get("content"),
                tool_calls = message.get("tool_calls"),
                **metrics(response),
            )
            # Only accepted claims end the loop
            if not message.get("tool_calls"):
                messages.append({"role": "user", "content": "You must use your tools: search more or submit your claims."})
                continue

            for call in message["tool_calls"]:
                name, arguments = call["function"]["name"], call["function"]["arguments"]
                # Malformed calls are reported back to the agent so that it can fix them
                try:
                    result, status = await functions[name](**arguments)
                except Exception as e:
                    result, status = f"Error: {type(e).__name__}: {e}", None
                    self.trace("tool_error", name = name, arguments = arguments, result = result)
                messages.append({"role": "tool", "tool_name": name, "content": result})
                if status:
                    yield status
                if self.claims:
                    return

    async def collect(
            self,
            docs: list[dict],
            reference: str,
            step: str,
            **data
        ) -> tuple[str, list[int]]:
        # Reranks the unseen documents against the reference, then registers the relevant ones
        seen = sorted({self.ids[doc["qdrant_id"]] for doc in docs if doc["qdrant_id"] in self.ids})
        new = [doc for doc in docs if doc["qdrant_id"] not in self.ids]
        texts = [pokemon_synthese(doc, self.language) for doc in new]
        scores = await rerank(reference, texts) if new else []
        relevant = [doc for score, doc in sorted(zip(scores, new), key = lambda x: -x[0]) if score > 0]
        relevant = relevant[:config["rerank"]["max_docs"]]
        ids = self.add(relevant)
        self.trace(
            step,
            **data,
            rerank = [
                {"id": self.ids.get(doc["qdrant_id"]), "qdrant_id": doc["qdrant_id"], "score": score, "text": text}
                for doc, score, text in zip(new, scores, texts)
            ],
            seen = [{"id": i, "qdrant_id": self.qdrant_ids[i]} for i in seen],
        )

        result = f"{len(ids)} new relevant documents."
        if ids:
            result += "\n" + self.listing(ids)
        if seen:
            result += "\nAlready seen: " + ", ".join(f"[{i}]" for i in seen)
        return result, ids

    async def search(
            self,
            query: str,
        ) -> tuple[str, str]:
        result, ids = await self.collect(await vector_search([query], self.language), f"user: {query}", "search", query = query)
        return result, f"📚 {len(ids)} documents found\n\n"

    async def lookup(
            self,
            name: str,
        ) -> tuple[str, str | None]:
        docs = await name_search([name], self.language)
        if not docs:
            # Typos are frequent: suggest the close names
            suggestions = list(dict.fromkeys(hit[0] for hit in await regex_search(name, self.language)))
            self.trace("lookup", name = name, suggestions = suggestions)
            result = f"Unknown Pokémon name: {name}."
            if suggestions:
                result += " Did you mean: " + ", ".join(suggestions) + "?"
            return result, None
        result, ids = await self.collect(docs, self.conversation, "lookup", name = name)
        return result, f"📖 {name}: {len(ids)} documents\n\n"

    async def feed(
            self,
            info: str,
        ) -> tuple[str, str]:
        self.trace("feed", info = info)
        return "Note shown to the user.", f"*{info}*\n\n"

    async def submit_claims(
            self,
            claims: list[dict],
        ) -> tuple[str, str | None]:
        if not claims:
            return "Failure to submit: the list of claims is empty.", None

        # Each claim is checked against the documents it cites, and only them
        scores, rejected = [], []
        for claim in claims:
            unknown = [s for s in claim["sources"] if s not in self.docs]
            if unknown or not claim["sources"]:
                scores.append(None)
                rejected.append(f"- \"{claim['claim']}\": cites unknown document ids {unknown}." if unknown
                                else f"- \"{claim['claim']}\": cites no document.")
                continue
            [score] = await check_claims("\n\n".join(self.docs[s] for s in claim["sources"]), [claim["claim"]])
            scores.append(score)
            if score <= 0:
                rejected.append(f"- \"{claim['claim']}\": not supported by documents {claim['sources']}.")
        self.trace(
            "submit_claims",
            claims = [
                {**claim, "qdrant_ids": [self.qdrant_ids.get(s) for s in claim["sources"]], "score": score}
                for claim, score in zip(claims, scores)
            ],
            rejected = rejected,
        )

        if rejected:
            return (
                "Failure to submit: some claims were not backed by the documents. No claim was accepted.\n"
                "Rejected claims:\n" + "\n".join(rejected) + "\n"
                "Fix or drop the rejected claims, search more if needed, then submit the whole list again."
            ), None
        # Supported claims may still be off-topic: only the relevant ones reach the answer
        relevance = await rerank(self.conversation, [claim["claim"] for claim in claims])
        self.trace(
            "claims_rerank",
            claims = [{"claim": claim["claim"], "score": score} for claim, score in zip(claims, relevance)],
        )
        self.claims = [claim["claim"] for claim, score in zip(claims, relevance) if score > 0]
        if not self.claims:
            return "Failure to submit: none of the claims is relevant to the user's request. Search more, then submit again.", None
        return "Claims accepted.", f"🪶 {len(self.claims)} claims elaborated\n\n"
