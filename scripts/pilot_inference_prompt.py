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
