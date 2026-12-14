import logging
import time
from fastapi import FastAPI
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

from .model import embed, logit, typed_gen, EOL_TEMPLATE, LAYER_FROM_LAST

app = FastAPI(title="Swissknife")


class EmbedRequest(BaseModel):
    texts: list[str]
    template: str = EOL_TEMPLATE
    layer_from_last: int = LAYER_FROM_LAST

class LogitRequest(BaseModel):
    instruction: str
    reference: str
    candidates: list[str]
    reference_label: str = "Reference"
    candidate_label: str = "Candidate"

class TypedGenRequest(BaseModel):
    prompt: str
    json_schema: dict

class ScoreRequest(BaseModel):
    candidates: list[str]
    score: bool = True

class RerankRequest(ScoreRequest):
    conversation: str

class CheckRegexRequest(ScoreRequest):
    request: str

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
    vectors = embed(body.texts, body.template, body.layer_from_last)
    return {"vectors": vectors, "dim": len(vectors[0]) if vectors else 0}

@app.post("/logit")
def logit_endpoint(body: LogitRequest):
    return {"logprobs": logit(**body.model_dump())}

@app.post("/typed_gen")
def typed_gen_endpoint(body: TypedGenRequest):
    start = time.perf_counter()
    output, tokens = typed_gen(body.prompt, body.json_schema)
    return {"output": output, "tokens": tokens, "duration": time.perf_counter() - start}

@app.post("/rerank")
def rerank(body: RerankRequest):
    return respond(logit(
        instruction="Is the following document relevant to the conversation?",
        reference=body.conversation,
        candidates=body.candidates,
        reference_label="Conversation",
        candidate_label="Document",
    ), body.score)

@app.post("/check_regex")
def check_regex(body: CheckRegexRequest):
    return respond(logit(
        instruction="Is the following Pokémon explicitly mentioned in the user's request?",
        reference=body.request,
        candidates=body.candidates,
        reference_label="Request",
        candidate_label="Pokémon",
    ), body.score)

@app.post("/check_claims")
def check_claims(body: CheckClaimsRequest):
    return respond(logit(
        instruction="Is this claim supported by the following documentation?",
        reference=body.documentation,
        candidates=body.candidates,
        reference_label="Documentation",
        candidate_label="Claim",
    ), body.score)
