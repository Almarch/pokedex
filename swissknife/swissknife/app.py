import logging
import time
from fastapi import FastAPI
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

from .model import embed, logit, typed_gen

app = FastAPI(title="Swissknife")


# None fields are left out, so that the defaults of model.py apply
class EmbedRequest(BaseModel):
    texts: list[str]
    template: str | None = None
    layer_from_last: int | None = None

class LogitRequest(BaseModel):
    instruction: str
    reference: str
    candidates: list[str]
    reference_label: str | None = None
    candidate_label: str | None = None
    chat: bool | None = None

class TypedGenRequest(BaseModel):
    prompt: str
    json_schema: dict

class ScoreRequest(BaseModel):
    candidates: list[str]
    score: bool = True

class RerankRequest(ScoreRequest):
    conversation: str

class Hit(BaseModel):
    name: str
    word: str
    sentence: str

class CheckRegexRequest(BaseModel):
    hits: list[Hit]
    score: bool = True

class CheckClaimsRequest(ScoreRequest):
    documentation: str

def respond(logprobs: list[dict], score: bool) -> dict:
    if score:
        return {"scores": [lp["Yes"] - lp["No"] for lp in logprobs]}
    return {"logprobs": logprobs}


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/embed")
def embed_endpoint(body: EmbedRequest):
    vectors = embed(**body.model_dump(exclude_none=True))
    return {"vectors": vectors, "dim": len(vectors[0]) if vectors else 0}

@app.post("/logit")
def logit_endpoint(body: LogitRequest):
    return {"logprobs": logit(**body.model_dump(exclude_none=True))}

@app.post("/typed_gen")
def typed_gen_endpoint(body: TypedGenRequest):
    start = time.perf_counter()
    output, tokens = typed_gen(body.prompt, body.json_schema)
    return {"output": output, "tokens": tokens, "duration": time.perf_counter() - start}

@app.post("/rerank")
def rerank(body: RerankRequest):
    return respond(logit(
        instruction="Does the following document answer the user's request?",
        reference=body.conversation,
        candidates=body.candidates,
        reference_label="Conversation",
        candidate_label="Document",
    ), body.score)

@app.post("/check_regex")
def check_regex(body: CheckRegexRequest):
    # The question is about the matched word, within its sentence
    logprobs = []
    for hit in body.hits:
        question = f'In the sentence above, does the word "{hit.word}" refer to the Pokémon {hit.name}?'
        logprobs += logit(
            instruction=question,
            reference=hit.sentence,
            candidates=[question],
            reference_label="Sentence",
            candidate_label="Question",
        )
    return respond(logprobs, body.score)

@app.post("/check_claims")
def check_claims(body: CheckClaimsRequest):
    return respond(logit(
        instruction="Is this claim supported by the following documentation?",
        reference=body.documentation,
        candidates=body.candidates,
        reference_label="Documentation",
        candidate_label="Claim",
    ), body.score)
