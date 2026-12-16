# Release

A model ships as four Hugging Face repos:

- safetensors (transformers);
- GGUF (llama.cpp, LM Studio, Ollama);
- MLX 8-bit;
- MLX 4-bit.

The dataset and the benchmark ship as two dataset repos. Everything is built and scored locally first, uploaded as **private**, reviewed, and only then made public.

## Builds

**MLX** (mlx-lm, affine, group size 64):

```bash
uv run --group mac python -m mlx_lm convert --hf-path MODEL --mlx-path NAME-mlx-bf16 --dtype bfloat16
uv run --group mac python -m mlx_lm convert --hf-path MODEL --mlx-path NAME-mlx-8bit -q --q-bits 8 --q-group-size 64
uv run --group mac python -m mlx_lm convert --hf-path MODEL --mlx-path NAME-mlx-4bit -q --q-bits 4 --q-group-size 64
```

**GGUF** (llama.cpp, pinned release):

```bash
python llama.cpp/convert_hf_to_gguf.py MODEL --outtype bf16 --metadata gguf-metadata.json --outfile NAME-BF16.gguf
llama-imatrix -m NAME-BF16.gguf -f calibration.txt -o imatrix.gguf -c 512 -ngl 99
llama-quantize NAME-BF16.gguf NAME-Q8_0.gguf Q8_0
llama-quantize --imatrix imatrix.gguf NAME-BF16.gguf NAME-Q6_K.gguf Q6_K      # also Q4_K_M and Q4_0
```

- **Metadata:** `gguf-metadata.json` sets the name, licence and base model. The converter reads the licence, languages and tags from the model card's front matter.
- **Calibration:** the importance matrix uses training conversations, not eval rows. It is about 24 per language, rendered with the chat template, so every language informs the 4-bit rounding.

**Chat template.** Qwen's template turns thinking on when a runtime asks for it. llama-server with `--jinja` does ask, and the answer then lands in `reasoning_content`. The released template always emits the empty think block the model was trained with, so every runtime works without flags. Change it in the model folder before converting; the GGUFs embed it.

## Choosing quantizations

Score every build on the same fixed subset (`scripts/mac/release_eval.sh`). Ship the ones within about 1 point of punctuation F1 of the original with no clear rise in failures, and label the weaker ones.

For Vesper Quill 0.8B:

- **Near-lossless:** 8-bit (GGUF Q8_0, MLX) and Q6_K.
- **Best small GGUF:** Q4_K_M.
- **Weaker:** Q4_0 and MLX 4-bit lose about 0.7–0.8 F1.
- **Not shipped:** MLX `mixed_4_6` gave nothing over plain 4-bit. DWQ was skipped: its teacher logits did not fit in a 64 GB Mac at a useful sample count.

## Upload

- **Private first:** under the personal account. Check that each repo is private before uploading files.
- **Verify:** compare each uploaded large file's sha256 (`HfApi().model_info(repo, files_metadata=True)`) with the local copy.
- **Test before publishing:** run every usage snippet in the card against the local files: transformers, `mlx_lm.generate`, and `llama-server` chat completions.
