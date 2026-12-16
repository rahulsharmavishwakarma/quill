"""Model-agnostic run helpers (from IndicEAR).

- batching: length-bucketed frame-budget batches, VRAM sizing, OOM backoff, LR scaling
- checkpoint: atomic resumable checkpoints, LATEST.json manifest, signal handling
- gpu: nvidia-smi sampler, runtime banner
- io: atomic JSON/JSONL writes
- parallel: run several jobs concurrently on one GPU
"""
