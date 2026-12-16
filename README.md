# Quill

Quill is a series of small models that clean up dictation for the [Vesper](https://github.com/rahulsharmavishwakarma/vesper) app. Each one turns raw speech-recognition text into punctuated, capitalized writing in many languages without adding, answering or translating anything. This repository holds the data pipeline, training, evaluation and release tooling for every model in the series.

| Model | Base | Languages | Result | Links |
|---|---|---|---|---|
| **Vesper Quill 0.8B** | Qwen3.5-0.8B | 21 + Hinglish, Tanglish | FLEURS held-out: meaning-check failures 6.8% → 0.3%, punctuation F1 9 → 78 | [model](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b) · [GGUF](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b-GGUF) · [MLX 8-bit](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b-MLX-8bit) · [MLX 4-bit](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b-MLX-4bit) · [data](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-data) · [bench](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-bench) · [details](models/vesper-quill-0.8b/) |

## How it works

1. **Rule pairs:** well-punctuated text (Sangraha, FineWeb-2, YODAS captions) is filtered, then turned back into dictation: punctuation and casing removed, numbers spoken, fillers added.
2. **Teacher pairs:** a larger model writes realistic dictations with clean versions. Only items that pass the meaning check are kept.
3. **Meaning check** (`quill.check.guard`): the gate for all data and the main test metric. It checks that words, numbers, negation and script are preserved.
4. **Training:** a full fine-tune with loss on the answer only, on a rented GPU over SSH. Runs are resumable and verified copies are synced to your machine.
5. **Evaluation and release:** scored locally (MPS, MLX, llama.cpp), then built as GGUF and MLX and published.

## Layout

```
src/quill/
  prompts.py, prompts.json   the Vesper app's exact prompts
  check/                     meaning check (guard), transliteration alignment (translit)
  data/                      sources/ (downloads), chunks, scoring, rules, fleurs, lexicon, teacher, export
  train/                     pack, data, trainer, generate, score
  runtime/                   checkpoints, batching, GPU sampling, parallel jobs (from IndicEAR)
scripts/colab/               GPU VM over SSH: push, setup, launch, jobs, status, sync, stop
scripts/mac/                 local evaluation: eval_local, release_eval
models/<name>/               one folder per model: card, training recipe, results
docs/                        data, training, evaluation, release
tests/                       pytest suite
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+. Run everything from the repo root; data and outputs go to git-ignored `raw/`, `data/`, `eval/`, `pack/` and `models/glotlid/`.

```bash
uv sync --group dev --group train
uv run pre-commit install                    # lint, format, secrets and shell checks on commit; tests on push

uv run python -m quill.check.guard           # meaning-check self-tests
uv run python -m pytest                      # test suite (add -m slow for the model-download test)
```

- **Data:** see [docs/data.md](docs/data.md), or download the ready-made [dataset](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-data).
- **Training:** see [docs/training.md](docs/training.md).
- **Evaluation:** see [docs/evaluation.md](docs/evaluation.md).
- **Release:** see [docs/release.md](docs/release.md).

Evaluate the released model on a Mac:

```bash
bash scripts/mac/eval_local.sh --follow      # MODEL defaults to rahulsharmavishwakarma/vesper-quill-0.8b
```

## Development

- `uv run pre-commit run --all-files` runs every check:
  - ruff (lint and format), shellcheck and gitleaks;
  - file hygiene and the uv lock check;
  - the meaning-check self-tests.
- CI runs the same checks and the tests on Python 3.12 and 3.13.
- Add a model to the series with a new `models/<name>/` folder (card, `recipe.json`, `results/`) and a row in the table above.

## Licence

The code is Apache-2.0 (`LICENSE`). The runtime helpers in `src/quill/runtime/` come from [IndicEAR](https://github.com/rahulsharmavishwakarma/indicear), also Apache-2.0. Each dataset row keeps the licence of its source; see the [dataset card](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-data). Models follow their base model's licence (Apache-2.0 for Vesper Quill 0.8B).
