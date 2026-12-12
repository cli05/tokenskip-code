"""Export Qwen development prompts for generation on Scholar."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from build_nemotron_pilot import read_jsonl
from pilot_inference_prompt import RETENTIONS, no_tags_messages
from prepare_pruning_pilot import messages_at

# Kept for reproducing the earlier concise-prompt pilot.
CONCISE_INSTRUCTION = (
    "Solve this programming problem in Python. Briefly state the algorithm and its time complexity "
    "in at most three sentences inside <reasoning> tags. Then give one final Python code block and stop. "
    "Put any code only in the final block."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/nemotron-pilot/dev.jsonl"))
    parser.add_argument("--model", type=Path, default=Path(".audit/models/qwen-mlx-4bit"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retentions", nargs="+", type=int, choices=RETENTIONS, default=[60, 100])
    parser.add_argument("--legacy-tagged", action="store_true",
                        help="Reproduce the original ratio prompts with <reasoning> tags")
    parser.add_argument("--concise", action="store_true",
                        help="Reproduce the earlier tagged concise-prompt control")
    args = parser.parse_args()
    if args.concise and args.legacy_tagged:
        parser.error("Choose either --concise or --legacy-tagged")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = read_jsonl(args.dev)
    if len(rows) != 14 or len({row["question_id"] for row in rows}) != 14:
        raise ValueError("Expected the original 14 unique dev problems")
    prompts = {}
    for retention in ((0,) if args.concise else args.retentions):
        examples = []
        for row in rows:
            if args.concise:
                messages = [{"role": "user", "content": CONCISE_INSTRUCTION + "\n\n" + row["question"]}]
            elif args.legacy_tagged:
                messages = messages_at(row, "", retention)[:1]
            else:
                messages = no_tags_messages(row["question"], retention)
            examples.append({
                "question_id": row["question_id"],
                "prompt_ids": tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=False, enable_thinking=False,
                ),
            })
        prompts[retention] = examples
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prompts, indent=2) + "\n")


if __name__ == "__main__":
    main()
