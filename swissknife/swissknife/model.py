import json
import logging
import threading
from collections import OrderedDict

import regex
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig, Mistral3ForConditionalGeneration

logger = logging.getLogger("swissknife")

MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
QUANTIZATION = "int8" # bf16 | int8 | nf4
LAYER_FROM_LAST = 3
PREFIX_CACHE_SIZE = 4
EMBED_BATCH_SIZE = 16
INTEGER_PATTERN = r"-?(0|[1-9]\d{0,9})" # at most 10 digits, so that the generation ends
CHAT_OPEN = "[INST]"
CHAT_CLOSE = "[/INST]"


def chat(user: str, assistant_prefix: str = "") -> str:
    # Chat template of the model, without system prompt: <s>[INST]user[/INST]assistant.
    # The BOS token is added by the tokenizer.
    return f"{CHAT_OPEN}{user}{CHAT_CLOSE}{assistant_prefix}"


# PromptEOL w/ chat template
# Jiang et al., 2023. Scaling Sentence Embeddings with Large Language Models
EOL_TEMPLATE = chat('This sentence: "{text}" means in one word:', '"')
# EOL_TEMPLATE = 'This sentence : "{text}" means in one word:"' # PromptEOL w/o chat template

quantization = {
    "bf16": None,
    "int8": BitsAndBytesConfig(load_in_8bit=True),
    "nf4": BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
}[QUANTIZATION]

tokenizer = AutoTokenizer.from_pretrained(MODEL, fix_mistral_regex=True)
tokenizer.padding_side = "left" # the last token of every text of a batch is in the last column
model = Mistral3ForConditionalGeneration.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    quantization_config=quantization,
    device_map="cuda",
    attn_implementation="sdpa",
    use_kernels=False, # no hub kernels: they are downloaded at runtime and need a C compiler
).eval()

# Keep the language tower only
del model.model.vision_tower, model.model.multi_modal_projector
torch.cuda.empty_cache()
language_model = model.model.language_model
lm_head = model.lm_head
device = lm_head.weight.device

yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
no_id = tokenizer.encode("No", add_special_tokens=False)[0]
logger.info(f"Yes token: {yes_id} {tokenizer.decode(yes_id)!r}, No token: {no_id} {tokenizer.decode(no_id)!r}")

# The Yes / No rows of lm_head in float32: bf16 logits are rounded to steps of 0.125 or more
yes_no_weight = lm_head.weight[[yes_id, no_id]].float()

# The text of each token alone, to test it against the typed_gen pattern
token_texts = [tokenizer.decode([i]) for i in range(len(tokenizer))]

lock = threading.Lock()
prefix_cache = OrderedDict()


@torch.inference_mode()
def embed(
        texts: list[str],
        template: str = EOL_TEMPLATE,
        layer_from_last: int = LAYER_FROM_LAST,
    ) -> list[list[float]]:
    # hidden_states has n_layers + 1 entries: [0] is the embedding output,
    # [-1] is the output of the last layer after the final norm.
    # Texts are left-padded in batches; the attention mask hides the padding
    # and the positions restart at 0 on the first real token of each text.
    vectors = []
    with lock:
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = tokenizer(
                [template.format(text=text) for text in texts[i:i + EMBED_BATCH_SIZE]],
                return_tensors="pt",
                padding=True,
            ).to(device)
            out = language_model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=(batch.attention_mask.cumsum(-1) - 1).clamp(min=0),
                output_hidden_states=True,
                use_cache=False,
            )
            vectors += out.hidden_states[-layer_from_last][:, -1].float().tolist()
    return vectors


@torch.inference_mode()
def logit(
        instruction: str,
        reference: str,
        candidates: list[str],
        reference_label: str = "Reference",
        candidate_label: str = "Candidate",
        chat: bool = True,
    ) -> list[dict]:
    # Chat template of the model, split between the prefix (CHAT_OPEN) and each branch (CHAT_CLOSE).
    # The question is repeated at the end of the user turn; the first token of the assistant turn is the answer.
    # Without chat template (chat=False), the same prompt without CHAT_OPEN and CHAT_CLOSE.
    # The prefix is cached; each candidate is a branch scored on top of it, one at a time.
    # Prefix and branches are tokenized separately so that the boundary never shifts.
    prefix = f"{CHAT_OPEN if chat else ''}{instruction}\n\n{reference_label}:\n{reference}\n\n{candidate_label}:\n"

    results = []
    with lock:
        if prefix not in prefix_cache:
            ids = tokenizer(prefix, return_tensors="pt").input_ids.to(device)
            prefix_cache[prefix] = language_model(input_ids=ids, use_cache=True).past_key_values
            if len(prefix_cache) > PREFIX_CACHE_SIZE:
                prefix_cache.popitem(last=False)
        prefix_cache.move_to_end(prefix)
        cache = prefix_cache[prefix]

        for candidate in candidates:
            branch = tokenizer.encode(
                f"{candidate}\n\n{instruction} Answer Yes or No.{CHAT_CLOSE if chat else ''}",
                add_special_tokens=False,
            )
            out = language_model(
                input_ids=torch.tensor([branch], device=device),
                past_key_values=cache,
                use_cache=True,
            )
            cache.crop(-len(branch)) # back to the prefix (a negative value removes that many tokens)
            hidden = out.last_hidden_state[0, -1]
            # Yes / No logits in float32; the normalization over the vocabulary stays in bf16
            # (it cancels out in the Yes - No score)
            yes, no = (yes_no_weight @ hidden.float()).tolist()
            logsumexp = lm_head(hidden).float().logsumexp(-1).item()
            results.append({"Yes": yes - logsumexp, "No": no - logsumexp})
    return results


def field_pattern(schema: dict) -> str:
    if "anyOf" in schema:
        return "|".join(field_pattern(s) for s in schema["anyOf"])
    if "enum" in schema:
        return "|".join(regex.escape(json.dumps(v)) for v in schema["enum"])
    if "const" in schema:
        return regex.escape(json.dumps(schema["const"]))
    if schema.get("type") == "boolean":
        return "true|false"
    if schema.get("type") == "integer":
        return INTEGER_PATTERN
    raise ValueError(f"Unsupported field: {schema}")


@torch.inference_mode()
def typed_gen(
        prompt: str,
        json_schema: dict,
    ) -> tuple[dict, int]:
    # A flat JSON object of Literal / bool / int fields, compact, in the schema's order.
    # Greedy decoding: at each step, the most likely token that keeps the text
    # a valid prefix of the pattern (partial match) is picked.
    # The prompt is the user turn of the chat template.
    pattern = regex.compile("\\{" + ",".join(
        regex.escape(json.dumps(name) + ":") + f"(?:{field_pattern(field)})"
        for name, field in json_schema["properties"].items()
    ) + "\\}")

    text = ""
    tokens = 0
    with lock:
        ids = tokenizer(chat(prompt), return_tensors="pt").input_ids.to(device)
        out = language_model(input_ids=ids, use_cache=True)
        while True:
            logits = lm_head(out.last_hidden_state[0, -1])
            for token in logits.argsort(descending=True).tolist():
                if pattern.fullmatch(text + token_texts[token], partial=True):
                    break
            text += token_texts[token]
            tokens += 1
            if pattern.fullmatch(text):
                break
            out = language_model(
                input_ids=torch.tensor([[token]], device=device),
                past_key_values=out.past_key_values,
                use_cache=True,
            )
    return json.loads(text), tokens
