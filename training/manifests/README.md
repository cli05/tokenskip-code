# Training dataset manifests

The [n=500 manifest](n500-problem-ids.json) identifies the selected 500 training and 100 development problems by ID and hash. It does **not** contain their statements, reasoning traces, final solutions, or the processed training JSONL files. Those records came from NVIDIA's [pinned Nemotron competitive-programming dataset](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2/tree/778afc98a9e027e10b3cd78020c120e93e142ef2/data), specifically `competitive_programming_python_00.jsonl` and `competitive_programming_python_01.jsonl`.

The [training scripts](../scripts/) read the pinned source and prepare the selected records. The source dataset and generated files are not committed to this repository. The [short-trace manifest](short-trace-verified-explanations.json) likewise records provenance and hashes rather than the complete trace dataset.
