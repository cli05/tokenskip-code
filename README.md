# TokenSkip for Python code generation

CS 577 project by Caleb Li and Advait Bhowmik. We test whether adapting LLMLingua-2 to programming reasoning improves the pass@1 versus generated-token tradeoff. A second experiment compares dataset and generator-produced traces as compressor supervision while both compressors prune the same dataset-derived generator training corpus.

[Read the completed 200-record audit](reports/nemotron-200.md).

## Reproduce the 200-record Nemotron audit

Requires Python 3.10+ and Docker for the execution stage. Run from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-audit.txt
python scripts/sample_nemotron.py --seed 577 --out .audit/nemotron-200.jsonl
docker pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
python scripts/audit_nemotron.py --input .audit/nemotron-200.jsonl --out reports --execute
```

Omit `--execute` for a structural audit and test lookup only. Add `--include-apps` to stream APPS source splits as well. This optional lookup can exceed 1 GB. The default run uses TACO when it can match the same problem. Public source data is read as JSONL or projected Parquet columns with revision pins. A cache next to the input makes reruns faster. Delete the ignored `.audit/` cache to repeat source downloads.

Each execution checks up to five deduplicated cases. The runner supports standard input and output with whitespace-token comparison. It skips Codeforces cases marked as interactive, file-based, or requiring a custom checker. Function-call problems and unsupported test encodings also remain unscored. Containers run without networking or host mounts under resource limits. A sampled pass is a screening result, and output mismatches can include valid outputs requiring a different checker.

The raw traces, tokenizer, recovered source tests, and checkpoints are ignored by Git. The committed report files contain counts, lengths, provenance, sample offsets, hashes, and outcomes.

## Project sequence

1. Audit Nemotron, choose a length budget, and prepare problem-disjoint splits.
2. Verify the execution harness and run a small generic-compression generator pilot.
3. Pilot keep/drop annotation, then fine-tune the programming compressor.
4. Train full-reasoning, generic-pruned, adapted-pruned, and code-only generator variants.
5. Run the matched trace-source comparison and measure pass@1, generated tokens, and latency on held-out benchmarks.

## Reproduce the 8,192-token pilot

[Read the pilot results and difficulty breakdown](reports/nemotron-pilot.md).

Set up the environment and obtain `.audit/nemotron-200.jsonl` and the Docker image using the commands above. Then run:

```sh
TOKENIZERS_PARALLELISM=false python scripts/select_nemotron_pilot.py --seed 577
python scripts/build_nemotron_pilot.py --seed 577 --include-apps
```

The selector scans distributed windows and two windows at the Python shard boundary. The boundary windows deliberately increase short-trace yield. The selector renders the pinned Qwen chat template with the full problem, 100% retention instruction, reasoning tags, code fence, and final code. Only examples at or below 8,192 tokens advance.

The build requires training-only provenance references. It selects a statement-matched upstream suite and requires every supported case in that suite to pass. It uses the same execution isolation, timeout, and stdin/stdout rules as the audit. The build saves train and development JSONL, plus a per-candidate verification manifest, under `data/nemotron-pilot/`. Each training row includes `messages` for SFT and separate `question`, `reasoning`, and `code` fields for pruning. The difficulty labels are retained as published and grouped into broad descriptive bins for comparison.
