# Evaluation

Evaluation runs locally, not on a rented GPU. It uses Apple MPS, MLX or llama.cpp on a Mac, or CUDA where available.

## Metrics (`quill.train.score`)

For every system, eval set and language:

| Metric | Meaning |
|---|---|
| `fail` | Share of outputs the [meaning check](data.md#meaning-check-quillcheckguard) rejects under the prompt's preset. Indic Balanced prompts are transliteration-aligned first. |
| `punct_f1` (and `.`, `,`, `?`) | Marks after each word (each character in Japanese), compared with the reference over aligned words. Marks at unaligned words count as misses or false marks. |
| `exact` | The output equals the reference |
| `unchanged` | The output equals the input (the model did nothing) |

It writes `<out>/<system>.json` and `summary.md`.

## Generation (`quill.train.generate`)

Greedy outputs on every eval prompt. It is resumable: each batch is appended, and a rerun skips finished prompts.

- **Backends:**
  - `--backend hf`: transformers on CUDA or MPS.
  - `--backend mlx`: mlx-lm.
  - `--backend llama`: a running llama-server.
- **Modes:**
  - `--mode chat`: the model's own chat template plus the app's custom-model prompt. This is how a fine-tuned model runs in Vesper.
  - `--mode app`: the shipped built-in prompt. This is the baseline.
- **Budget:** at most 1.6 × the input tokens + 24 new tokens. The model's end-of-turn tokens always stop generation.
- **`--per-lang K`:** a fixed subset of up to K rows per set and language, chosen by id hash, for comparing builds quickly.

## On a Mac

```bash
bash scripts/mac/eval_local.sh --follow                        # MODEL (Hub id, dir or model.tar), NAME, MODE, LIMIT, SETS
MODE=app MODEL=Qwen/Qwen3.5-0.8B NAME=baseline bash scripts/mac/eval_local.sh
RUN=~/quill-runs/<date> bash scripts/mac/release_eval.sh      # every GGUF and MLX build on the fixed subset
```

- **`eval_local.sh`:** runs in the background (nohup, nice 10, caffeinate) with an MPS memory cap (`MPS_MEM_GB`). It also has `--status` and `--stop`.
- **`release_eval.sh`:** starts llama-server for each GGUF and runs mlx-lm for each MLX folder. `LANE=gguf` and `LANE=mlx` run side by side.

Estimate memory before heavy local jobs. Distillation-style quantization (mlx-lm DWQ), for example, stores teacher logits per sample: about 250 MB per 512-token sample with Qwen3.5's 248k vocabulary.

## Benchmark

`python -m quill.bench OUT --pack pack --system NAME=preds.jsonl[:subset] ...` builds [Vesper Quill Bench](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-bench): every system's output on identical prompts, the per-output meaning-check verdict and reasons, punctuation counts, and scores per set and language.

## Vesper Quill 0.8B

All 12,824 held-out prompts:

| Set | Qwen3.5-0.8B + Vesper's built-in prompt (fail % / punct F1) | Vesper Quill (fail % / punct F1) |
|---|---:|---:|
| FLEURS held-out (8,749, 21 languages) | 6.8 / 9.1 | 0.3 / 78.3 |
| Held-out web (1,127) | 6.6 / 5.9 | 0.8 / 78.1 |
| Rule validation (2,392) | 6.6 / 41.6 | 0.8 / 82.1 |
| Teacher validation (556) | 9.5 / 28.4 | 1.8 / 75.8 |

The base model with Vesper's built-in prompt returned 83% of FLEURS inputs unchanged. Per-language and per-format results are in [models/vesper-quill-0.8b](../models/vesper-quill-0.8b/).
