"""Extract supervised Python solutions and their source references."""

import json
import re

PROMPT_MARKER = "# Your code here\n```\n\n"
PYTHON_BLOCK = re.compile(r"(?ms)^```(?:python|py)[ \t]*\r?\n(.*?)^```[ \t]*(?:\r?\n|$)", re.IGNORECASE)


def references(record):
    fields = [record.get(key) for key in ("dataset", "split", "index")]
    names, splits, indices = (v if isinstance(v, list) else [v] for v in fields)
    if len(names) > 1 and len(indices) == 1:
        try:
            indices = json.loads(indices[0])
        except (TypeError, ValueError):
            return []
    if not isinstance(indices, list) or not len(names) == len(splits) == len(indices):
        return []
    try:
        return [(str(name), str(split), int(idx)) for name, split, idx in zip(names, splits, indices, strict=True)
                if name and split and int(idx) >= 0]
    except (TypeError, ValueError):
        return []


def extract(record):
    messages = record.get("messages", [])
    if [entry.get("role") for entry in messages] != ["user", "assistant"]:
        return "", "", "", "", "unsupported_roles"
    prompt = str(messages[0].get("content") or "")
    question = prompt.partition(PROMPT_MARKER)[2].strip()
    response = str(messages[1].get("content") or "")
    reasoning = str(messages[1].get("reasoning_content") or "").strip()
    blocks = PYTHON_BLOCK.findall(response)
    if not question:
        status = "unrecognized_prompt"
    elif not reasoning:
        status = "missing_reasoning"
    elif len(blocks) != 1 or not blocks[0].strip():
        status = "missing_or_ambiguous_code"
    else:
        status = "parsed"
    return prompt, question, reasoning, blocks[0] if len(blocks) == 1 else "", status
