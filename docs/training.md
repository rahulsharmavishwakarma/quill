# Training

Training is a full fine-tune of a small chat model, with the loss on the answer only. It runs on a rented GPU (Colab over SSH) and is resumable. Evaluation runs locally afterwards (see [evaluation](evaluation.md)).

## Pack

```bash
uv run python -m quill.train.pack     # pack/: train, val, eval (.jsonl.gz) + PACK.json with sha256
```

The pack holds chat-formatted rows built with `quill.prompts`: system, user, and for training rows the assistant turn. Teacher rows carry a sampling weight `w` (2 by default), but **the trainer does not use it yet**: every row is sampled once per epoch, as Vesper Quill 0.8B was trained. Eval rows also carry `app_prompt`, the shipped app's own prompt for the base model, which is used for the baseline.

## Recipe (`quill.train.trainer`)

- **Precision:** fp32 master weights, bf16 autocast.
- **Optimizer:** AdamW (fused, betas 0.9/0.95), linear warmup, then cosine decay to `--min-lr-ratio`, gradient clip 1.0.
- **Loss:** answer-only. The prompt is masked, and the vocabulary projection runs only on answer positions. The loss is summed over the step and divided by the step's answer tokens, so splitting a step into micro-batches leaves the gradient unchanged.
- **Batches:** length-bucketed with a fixed token budget per optimizer step (`--batch-tokens`, 65,536). The schedule is deterministic from the seed and step.
- **Memory:** micro-batch splits are autotuned against `--vram-share`. On OOM they double and the step is retried.
- **Validation:** every `--val-every` steps. The best weights (bf16 safetensors) are kept, and the export uses them.
- **Qwen3.5:** loaded as `AutoModelForImageTextToText` with the vision tower frozen. The export writes `<|im_end|>` into `generation_config.eos_token_id`, because Qwen3.5 ships no generation config.

Vesper Quill 0.8B: Qwen3.5-0.8B, 2 epochs (1,881 steps), learning rate 2e-5, on one A100 40 GB at about 15,700 tokens/s, in about 2 hours. Validation loss went from 0.165 to 0.060 and was flat after about step 750, so one epoch would likely do.

## Colab over SSH

These use the [colab CLI](https://github.com/googlecolab/google-colab-cli). Colab allows one SSH connection per runtime, so every Mac-side script shares one multiplexed socket (`scripts/colab/lib/transport.sh`).

```bash
colab new --gpu A100 -s quill
bash scripts/colab/push.sh quill                                      # src/, scripts/, pack/ -> /content/quill (HF token copied, never printed)
bash scripts/colab/colab_ssh.sh quill 'bash /content/quill/scripts/colab/launch.sh setup /content/quill/scripts/colab/setup_env.sh'
bash scripts/colab/colab_ssh.sh quill 'JOBS="baseline qwen" SHARE=0.8 bash /content/quill/scripts/colab/launch.sh all /content/quill/scripts/colab/run_all.sh'
RUNS=qwen bash scripts/colab/sync_all.sh quill                        # Mac: checkpoints, best weights, model.tar, preds
bash scripts/colab/colab_ssh.sh quill 'bash /content/quill/scripts/colab/status.sh'
colab stop -s quill                                                   # release as soon as the model is copied
```

- **Jobs:** `run_all.sh` runs the jobs named in `JOBS` in parallel on one GPU (`quill.runtime.parallel`). Each job (`job.sh`) trains, exports and generates. The script then scores everything and writes `ALL_DONE` or `ALL_FAILED`.
- **Resuming:** checkpoints are atomic and listed in `LATEST.json` with their sha256. A rerun of the same command resumes, and refuses if the config hash changed. SIGTERM saves a checkpoint before exiting.
- **Sync:** `sync_runs.sh` pulls only files the manifest lists, verifies their hashes, and never overwrites the local manifest with an unverified one.

**Lessons from the first run:**

- A stale SSH session can hold the single slot. `colab exec -f probe.py` reaches the kernel without SSH; use it to inspect, or to kill the stale `sshd`.
- Don't let a run end on a one-shot watcher. Keep monitoring until the runtime is released; the runtime idled for hours once when an SSH watcher hung.
- Pull the best weights and the final model, not every 9 GB optimizer checkpoint.
