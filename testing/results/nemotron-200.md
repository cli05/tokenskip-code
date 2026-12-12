# Nemotron Python audit

**Decision.** Nemotron has a usable reasoning/code schema and source provenance. Start the training pilot with a purposefully selected short-trace slice. In this diagnostic sample, only three records both pass the sampled checks and fit within an 8,192-token budget before chat formatting. Review the alternative OpenCodeReasoning-2 lengths and verification yield if the short-trace slice is too small.

## What we checked

We fetched 100 records from each of the two [Nemotron competitive-programming Python shards](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2), pinned at revision `778afc98a9e027e10b3cd78020c120e93e142ef2`. Seed 577 selects a byte offset in each of 10 equal-width intervals per shard. We skip the partial line at each offset and take the next 10 complete records. This is a reproducible, byte-based diagnostic sample. Shard ordering and longer records can affect inclusion, and 159 of 200 records come from Codeforces. The counts describe this sample.

The auditor strips the dataset's problem-solving prompt wrapper, reads `assistant.reasoning_content`, and extracts the single fenced Python block from `assistant.content`. It checks Python syntax and matches the original problem statement before borrowing tests. It records every provenance reference, including alternate source datasets for the same problem. There are 195 distinct problem IDs and 195 normalized statement hashes across the 200 records. Twenty-two records have at least one non-training source reference and need review before creating problem-disjoint splits.

## Execution results

| Outcome | Records |
| --- | ---: |
| Parsed with separate reasoning and syntax-valid Python | 200 |
| At least one upstream statement matched | 200 |
| Scored with supported source tests | 152 |
| Passed all sampled cases | 93 |
| Output mismatch | 46 |
| Runtime error | 8 |
| Timeout | 5 |
| No supported tests in this audit | 48 |

The scored records used 83 Open-R1 Codeforces suites, 68 TACO suites, and one CodeContests suite. We selected up to five distinct cases per record and stopped at the first failure. The runner executed 503 cases in network-disabled Docker containers. It compares whitespace-delimited output and caps each case at three seconds. Interactive and file-based problems, function-call inputs, and Codeforces custom checkers are outside the current runner. We skipped the optional APPS download because every APPS-linked record also had a TACO reference. The detailed manifest distinguishes a matched problem from one whose tests were executable.

These are screening outcomes. Some suites are incomplete, and exact output comparison can reject an alternative correct output. Fifty-eight of the 93 passing records passed five cases. Full verification and benchmark overlap checks belong to dataset preparation before training.

## Length results

Counts use the pinned Qwen2.5-Coder-3B-Instruct tokenizer. The triplet is problem statement, reasoning, and final code before chat formatting.

| Segment | Median tokens | 90th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Reasoning | 52,176.5 | 100,541 | 113,907 |
| Final Python code | 843 | 2,019 | 4,485 |
| Full triplet | 54,579 | 101,359 | 116,149 |

| Triplet budget | Records within budget | Within budget and passed sampled tests |
| --- | ---: | ---: |
| 2,048 | 3 | 2 |
| 4,096 | 5 | 2 |
| 8,192 | 9 | 3 |
| 16,384 | 19 | 6 |

For the next pilot, filter on the formatted full-triplet length and verified source tests before labeling. Apply the same eligible examples to all generator conditions. Record the resulting difficulty mix so that findings are interpreted for the population actually used.

[Audit summary](nemotron-200-summary.json) · [Per-record manifest](nemotron-200-manifest.jsonl) · [Reproduction instructions](../../README.md)
