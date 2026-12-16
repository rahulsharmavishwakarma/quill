# Results

- `full/`: all 12,824 held-out prompts. `baseline` is Qwen3.5-0.8B with Vesper's built-in prompt; `vesper-quill-0.8b` is the fine-tuned model in bf16 (transformers on an A100).
- `formats/`: a fixed 3,138-prompt subset (`--per-lang 40`), with every release build on an Apple M5 Pro. `bf16-hf` and `baseline` are the full-run outputs restricted to the same rows; `gguf-*` ran on llama.cpp b12852 (commit bb5aacd), `mlx-*` on mlx-lm 0.32.2.

Each `<system>.json` maps eval set → language → {n, fail, exact, unchanged, punct_f1, period_f1, comma_f1, question_f1, reasons}. Produced by `python -m quill.train.score`.
