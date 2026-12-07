# Programming-adapted LLMLingua-2 checkpoint

This directory contains the final adapted compressor used for the `adapted` Qwen condition in the n=500 pilot. Training completed two epochs; see `training-summary.json`.

The 677 MB `model.safetensors` file is stored with Git LFS. After cloning the repository, run `git lfs pull` to obtain the weights. Load this directory with `AutoTokenizer.from_pretrained(...)` and `AutoModelForTokenClassification.from_pretrained(...)`, or pass its path to the project's adapted pruning script.

SHA-256 of `model.safetensors`: `01b6323f349516bc1051260f83b39f9688d4fc8750b171bc9e0119f81f98b382`.
