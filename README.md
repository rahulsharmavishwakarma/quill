# Vesper Quill

Data and training pipeline for [Vesper Quill 0.8B](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b), the small model that cleans up dictation in the [Vesper](https://github.com/rahulsharmavishwakarma/vesper) app. It adds punctuation and capitalization to raw speech-recognition text in 21 languages plus Hinglish and Tanglish, and it never adds, answers or translates anything.

| | |
|---|---|
| Model | [vesper-quill-0.8b](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b) · [GGUF](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b-GGUF) · [MLX 8-bit](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b-MLX-8bit) · [MLX 4-bit](https://huggingface.co/rahulsharmavishwakarma/vesper-quill-0.8b-MLX-4bit) |
| Data | [vesper-quill-data](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-data): 144k training pairs, 11k test |
| Result | FLEURS held-out, 21 languages: meaning-check failures 6.8% → 0.3%, punctuation F1 9 → 78 against the base model with Vesper's earlier prompt |

## How it works

1. **Rule pairs:** take well-punctuated text (Sangraha, FineWeb-2, YODAS captions), filter it, and turn each sentence back into dictation by removing punctuation and casing, speaking the numbers and adding fillers.
2. **Teacher pairs:** a larger model (Qwen4-35B-A3B) writes realistic dictations with a clean version, in a developer and an everyday setting. Only items that pass the meaning check are kept.
3. **Meaning check** (`guard.py`): the gate for all data and the main test metric. Minimal output must keep every word; Balanced output stays within an edit budget and keeps numbers, negation and script.
4. **Training:** full fine-tune of Qwen3.5-0.8B on a Colab GPU over SSH. Loss is on the answer only. Runs are resumable and checkpoints are synced to your machine.
5. **Evaluation:** greedy outputs on the held-out sets, then meaning-check failures and punctuation F1. It runs on a Mac (MPS, MLX or llama.cpp) or a GPU.

## Layout

| Path | What |
|---|---|
| `fetch_sangraha.py`, `fetch_foreign.py`, `fetch_romanized.py`, `fetch_yodas_text.py`, `yodas_filter.py` | Download the source text into `raw/` |
| `collect_chunks.py`, `score_chunks.py`, `build_rule_data.py` | Rule pairs into `data/rule/`, plus the held-out web set |
| `build_eval.py` | FLEURS held-out set into `eval/` (reads the FLEURS `dev.tsv`/`test.tsv` text) |
| `gen_teacher.py`, `lexicon.py`, `translit.py` | Teacher pairs into `data/teacher/` (plan, run against any OpenAI-compatible server, verify, top-up) |
| `guard.py` | Meaning check (`python guard.py` runs its self-tests) |
| `prompts.py`, `prompts.json` | The app's exact prompts (refresh with `python prompts.py --refresh /path/to/vesper/crates`) |
| `build_release_dataset.py` | The published Parquet dataset |
| `train/writer/` | Pack, tokenize, train, generate (transformers, MLX, llama.cpp backends) and score |
| `train/scripts/` | Colab over SSH: push, setup, launch, status, sync, stop; Mac: `eval_local.sh`, `release_eval.sh` |
| `train/tests/` | Loss and stop-token tests |

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

**Data** (or download it ready-made from the dataset repo):

```bash
uv run python fetch_sangraha.py; uv run python fetch_foreign.py; uv run python fetch_romanized.py; uv run python fetch_yodas_text.py
uv run python yodas_filter.py $(ls raw/yodas/data)
uv run hf download google/fleurs --repo-type dataset --include "data/*/dev.tsv" "data/*/test.tsv" --local-dir raw/fleurs   # text only
uv run python build_eval.py
uv run --group data python collect_chunks.py
uv run --group data python score_chunks.py all && uv run --group data python score_chunks.py nll --commas
uv run python build_rule_data.py

uv run python gen_teacher.py plan
TEACHER_API_KEY=... uv run python gen_teacher.py run --url https://<endpoint>/v1 --model <name> --workers 8   # resumable
uv run python gen_teacher.py verify
```

`gen_teacher.py run` works with vLLM, llama.cpp or LM Studio servers. Use `--no-template-kwargs --reasoning-none` for LM Studio. The key comes from `TEACHER_API_KEY` or `~/.config/vesper-teacher.key` and is never printed.

**Pack and train** (Colab GPU over SSH with the [colab CLI](https://github.com/googlecolab/google-colab-cli)):

```bash
cd train
uv run python -m writer.pack                                        # train/pack/: chat-formatted train, val, eval
colab new --gpu A100 -s writer && bash scripts/push.sh writer      # code + pack to the VM (HF token copied, never printed)
bash scripts/colab_ssh.sh writer 'bash /content/writer/scripts/launch.sh setup /content/writer/scripts/setup_env.sh'
bash scripts/colab_ssh.sh writer 'JOBS="baseline qwen" bash /content/writer/scripts/launch.sh all /content/writer/scripts/run_all.sh'
RUNS=qwen bash scripts/sync_all.sh writer                           # checkpoints, best weights, model.tar to ~/vesper-quill-runs/
colab stop -s writer                                                # release the GPU as soon as the model is copied
```

A rerun of the same command resumes from the last checkpoint. SIGTERM saves a checkpoint first.

**Evaluate on a Mac:**

```bash
bash train/scripts/eval_local.sh --follow                           # MPS, all 12,824 prompts, then scores
LIMIT=10 bash train/scripts/eval_local.sh                           # quick check
RUN=~/vesper-quill-runs/<date> bash train/scripts/release_eval.sh   # every GGUF and MLX build on a fixed subset
```

**Tests:** `uv run --group dev pytest train/tests` and `uv run python guard.py`.

## Licence

Code: Apache-2.0 (see `LICENSE`). The data has the licences of its sources; see the [dataset card](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-data). The runtime helpers in `train/writer/runtime/` come from [IndicEAR](https://github.com/rahulsharmavishwakarma/indicear), also Apache-2.0.
