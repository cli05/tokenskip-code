"""Shared, development-selected prompt for reasoning and code generation."""

RETENTIONS = (40, 60, 80, 100)
SHORT_REASONING_TOKENS = 256


def short_trace_messages(question, retention=None):
    if retention is not None and retention not in RETENTIONS:
        raise ValueError(f"Unsupported reasoning retention: {retention}")
    ratio = "" if retention is None else f"Reasoning retention: {retention}%. "
    return [{
        "role": "user",
        "content": (
            "Solve this programming problem in Python. " + ratio + "Explain the algorithm in at most "
            f"{SHORT_REASONING_TOKENS} tokens, then give one final Python code block and stop.\n\n"
            + question
        ),
    }]


def explain_verified_code_messages(question, code):
    return [{
        "role": "user",
        "content": (
            "Briefly explain how the verified Python solution below solves the problem. "
            "Describe the algorithm, the important invariant or edge case, and its complexity "
            "in at most 120 words. Output the explanation only and stop.\n\n"
            f"Problem:\n{question}\n\nVerified solution:\n```python\n{code.rstrip()}\n```"
        ),
    }]


def no_tags_messages(question, retention):
    if retention not in RETENTIONS:
        raise ValueError(f"Unsupported reasoning retention: {retention}")
    return [{
        "role": "user",
        "content": (
            f"Solve this programming problem in Python. Reasoning retention: {retention}%. "
            "Briefly explain the algorithm, then give one final Python code block and stop.\n\n"
            + question
        ),
    }]


def no_tags_training_messages(question, reasoning, code, retention, *, short_trace=False):
    """Match the default generation prompt with an untagged reasoning/code target."""
    if not reasoning.strip() or not code.strip():
        raise ValueError("Training examples require reasoning and final code")
    prompt = short_trace_messages if short_trace else no_tags_messages
    return [
        *prompt(question, retention),
        {
            "role": "assistant",
            "content": f"{reasoning.strip()}\n\n```python\n{code.rstrip()}\n```",
        },
    ]
