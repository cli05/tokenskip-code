# Programming-adapted LLMLingua-2 with a Qwen3.5-9B teacher

This binary token classifier starts from the released multilingual BERT LLMLingua-2 checkpoint. It trained for two epochs on keep/drop labels from Qwen3.5-9B. The [training summary](training-summary.json) records model revisions, split hashes, validation metrics, and Scholar job 503251. Both split hashes match the [original Nemotron ID manifest](../../../training/manifests/n500-problem-ids.json).

From the repository root, fetch and verify the Git LFS weights:

```bash
git lfs pull --include="adapters/compressors/adapted-compressor-qwen35/model.safetensors" --exclude=""
(cd adapters/compressors/adapted-compressor-qwen35 && sha256sum -c SHA256SUMS)
```

Load this directory with `AutoTokenizer` and `AutoModelForTokenClassification`, or pass it as `--compressor` to the project’s pruning scripts. The class-1 probability is the keep score. The checkpoint weights have SHA-256 `6a22f74f6096c7696b0b82edb7dc7bf82e052886cab17a7def4f83ef343e5c6c`.
