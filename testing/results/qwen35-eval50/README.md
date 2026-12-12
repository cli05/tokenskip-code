# Qwen3.5-9B n=500 generator comparison

Five conditions used the same 50 held-out programming problems with source tests. The four SFT conditions used the same 500 Nemotron training problem IDs, one epoch of 500 updates, and Qwen3.5-9B as the generator base. The generic and adapted compressor targets each used 125 training examples at 40%, 60%, 80%, and 100% requested reasoning retention; final code was always retained. The adapted targets used the [Qwen3.5-labeled programming compressor](../../../adapters/compressors/adapted-compressor-qwen35/). The base condition had no SFT.

At evaluation, each problem received one answer using seeded sampling (temperature 0.7, top-p 0.8, top-k 20; per-problem seeds 577–626) and a 4,096-new-token cap. The code-only generator received a code-only prompt. All other generators received the same **100% reasoning retention** prompt. The 40%, 60%, and 80% evaluation prompt conditions have not been run in this comparison. Pass@1 requires passing all source tests for a problem; every selected problem stays in the denominator.

| Generator | Training target | Pass@1 | Cap hits | Extractable code | Mean total tokens | Mean latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen3.5-9B | No SFT | 31/50 (62%) | 3 | 47/50 | 1,338.04 | 52.05 s |
| Code-only SFT | Final code only | 17/50 (34%) | 0 | 50/50 | 645.46 | 14.48 s |
| Full-reasoning SFT | Nemotron reasoning and final code | 32/50 (64%) | 17 | 38/50 | 3,001.26 | 168.83 s |
| Released LLMLingua-2 SFT | Compressed reasoning and final code | 32/50 (64%) | 12 | 37/50 | 2,285.92 | 120.59 s |
| Qwen3.5-adapted LLMLingua-2 SFT | Adapted compressed reasoning and final code | 27/50 (54%) | 20 | 37/50 | 3,168.20 | 176.09 s |

**Extractable code** means the scorer found a complete Python fence (or syntax-valid plain code), not necessarily that the model reached its intended final answer. The scorer takes the last complete Python fence after the last `</reasoning>` marker. A generation can hit the cap after emitting a code block. For the adapted model, 7 of 20 capped outputs had extractable code and 2 of those passed; the other 13 capped outputs had no extractable code. For the released-compressor model, all 12 capped outputs lacked extractable code, and one uncapped output lacked code. Thus both have 37/50 extractable code despite different cap counts. These categories overlap and must not be added.

The adapted model's 27/50 result is five fewer passes than the released-compressor model's 32/50 under this prompt. This does not establish whether a different retention prompt, decoding policy, or output budget would change the ordering.

## Published artifacts

- [`scores/`](scores/) contains all 50 per-problem source-test outcomes and token/latency measurements for each condition.
- [`generations/`](generations/) contains the corresponding sampled outputs and decoding metadata. These files do not contain problem statements or source tests.
- [`adapters/qwen3.5-9b/`](../../../adapters/qwen3.5-9b/) contains the four QLoRA adapters and loading notes; the public Qwen3.5-9B base model is not mirrored here.
- [`testing/scripts/generate_qwen35_eval50.py`](../../scripts/generate_qwen35_eval50.py), [`training/scripts/train_qwen35_generic_qlora.py`](../../../training/scripts/train_qwen35_generic_qlora.py), and the `training/jobs/n500/qwen35_*` and `testing/jobs/n500/qwen35_*` Slurm files contain the run code. The score parser is [`testing/scripts/score_n500_dev.py`](../../scripts/score_n500_dev.py).

The five score files contain exactly 50 rows in the same problem order, matching their generation files. Mean total tokens are prompt plus generated tokens. Mean latency is per-problem model generation time on Scholar, excluding queue time and source-test execution. The training used 4,096-token windows with overlap for examples longer than one window, covering each target token once.
