"""Shared code-extraction and completion rules for the pilot evaluators."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import re

from nemotron_records import PYTHON_BLOCK

CODE_OPEN = re.compile(r"(?im)^```(?:python|py)[ \t]*\r?\n")


def syntax_passes(code):
    try:
        compile(code, "<candidate>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def parse_completion(text):
    """Prefer the final Python fence outside reasoning; accept unfenced valid Python."""
    close = text.rfind("</reasoning>")
    if close >= 0:
        prefix = text[:close]
        think = prefix.split("<reasoning>", 1)[-1].strip()
        tail = text[close + len("</reasoning>"):]
        if blocks := PYTHON_BLOCK.findall(tail):
            return think, blocks[-1], "reasoning_tags_and_fence"
        if tail.strip() and syntax_passes(tail.strip()):
            return think, tail.strip(), "reasoning_tags_and_plain_code"
        return think, None, "missing_final_code"

    openings = list(CODE_OPEN.finditer(text))
    if openings:
        blocks = list(PYTHON_BLOCK.finditer(text))
        if blocks and blocks[-1].start() == openings[-1].start():
            block = blocks[-1]
            return text[:block.start()].replace("<reasoning>", "", 1).strip(), block[1], "fence_only"
        return text[:openings[-1].start()].replace("<reasoning>", "", 1).strip(), None, "unclosed_fence"
    if text.strip() and syntax_passes(text.strip()):
        return "", text.strip(), "plain_code"
    return text.replace("<reasoning>", "", 1).strip(), None, "missing_final_code"


def first_program(text):
    """Use the first closed Python block, or a bare Python response."""
    blocks = PYTHON_BLOCK.findall(text)
    return (blocks[0] if blocks else text.strip()), len(blocks)
