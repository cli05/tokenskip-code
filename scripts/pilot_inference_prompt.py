"""Shared, development-selected prompt for reasoning and code generation."""

RETENTIONS = (40, 60, 80, 100)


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


def no_tags_training_messages(question, reasoning, code, retention):
    """Match the default generation prompt with an untagged reasoning/code target."""
    if not reasoning.strip() or not code.strip():
        raise ValueError("Training examples require reasoning and final code")
    return [
        *no_tags_messages(question, retention),
        {
            "role": "assistant",
            "content": f"{reasoning.strip()}\n\n```python\n{code.rstrip()}\n```",
        },
    ]
