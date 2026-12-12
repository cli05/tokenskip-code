# Nemotron 8,192-token pilot

The pilot contains **75 distinct problems**, split into 61 training and 14 development records. Median formatted length is 3,305 Qwen tokens and the maximum is 8,176.

## Selection and verification

We scanned 72 MiB across the pinned Nemotron Python shards with seed 577. Twenty-four distributed windows contribute 48 MiB and two windows near the seam contribute 24 MiB. The seam windows target a concentration of short records. This is a bounded pilot search and the counts apply to these ranges.

| Stage | Records |
| --- | ---: |
| Complete records in the windows | 1,226 |
| Parsed, syntax-valid, and within 8,192 rendered Qwen tokens | 726 |
| All upstream references are from training splits | 122 |
| Statement matched to supported source tests | 106 |
| Passed the selected source suite | 75 |
| Final training / development | 61 / 14 |

One record failed parsing or syntax validation. Of the 106 scored rows, 29 had output mismatches and two had runtime errors. Each retained row passed every supported case in its selected source suite. The selection ranks suites marked complete first, then suites with unspecified completeness, then suites marked incomplete. Within each group it prefers more eligible cases. Across the 75 retained rows, 45 suite selections came from CodeContests, 27 from TACO, and three from Open-R1 Codeforces. The retained rows passed 1,725 cases, with a median of three cases per row. Twenty-five rows had one supported case. One of the three selected Codeforces suites is explicitly marked incomplete.

Supported cases are deduplicated stdin/stdout pairs within the runner's 256 KiB per-case input-plus-output limit. The runner uses whitespace-token comparison and a three-second timeout. It excludes cases requiring unsupported invocation or custom checkers. CodeContests verification uses the released public and private tests. The verification manifest identifies the source row and the number of cases for every scored example.

The split uses published problem IDs, normalized statement hashes, and upstream source references to remove duplicates before assignment. All retained references are identified as upstream training records. Evaluation benchmark overlap requires a separate check.

## Difficulty shift

| Published difficulty group | Original audit (200) | All pilot scan (1,226) | Within budget (726) | Training-only provenance (122) | Final pilot (75) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Introductory or easy | 0 | 821 | 622 | 32 | 15 |
| Interview or medium | 21 | 156 | 45 | 31 | 12 |
| Hard or competition | 52 | 57 | 1 | 1 | 1 |
| Rating 800–1599 | 0 | 37 | 25 | 25 | 21 |
| Rating 1600+ | 120 | 113 | 4 | 4 | 2 |
| Other numeric or unknown | 7 | 42 | 29 | 29 | 24 |

The length filter shifts introductory or easy labels from 67% of the scanned records to 86% of the short candidates. The upstream split filter lowers that share to 26%, principally because most of the short introductory records reference APPS test. The final pilot has 20% introductory or easy and 28% rated 800–1599. Only 4% are labeled hard or rated 1600+, versus 86% in the original audit. These bins describe the published labels. Numerical labels 0–3 and unknown values stay separate because the sources use different difficulty scales. The 14-record development split contains no hard or 1600+ rows.

## Data origin and attribution

The examples are derived from NVIDIA's [Nemotron-SFT-Competitive-Programming-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2) release, revision `778afc98a9e027e10b3cd78020c120e93e142ef2`. The dataset card describes CC BY 4.0, ODC-By for Codeforces data, and source-specific terms. Rows preserve the published license field and source references. The pipeline adds Qwen chat formatting, selection, source verification, and data splits. Consult the dataset card and referenced upstream datasets for their terms.

[Machine-readable statistics](nemotron-pilot-summary.json) and [reproduction instructions](../../README.md).
