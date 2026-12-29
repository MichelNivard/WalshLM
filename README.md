# WalshLM

WalshLM studies how much of SmolLM2's behavior survives when each projection matrix uses 4.5, 3 or 2.5 bits per weight. The four independent tracks cover Base and Instruct at 135M and 1.7B. All seven projections in every transformer block are fitted. Embeddings, the tied output head and normalization stay in BF16. The model choices and common-prefix comparisons are complete. Full task evaluation is in progress. See the [task results](TASKS.md), [locked token scores](BENCHMARKS.md), [study lock](configs/locked.json) and [storage measurements](results/storage.csv). The public models are pending.

[Protocol](PROTOCOL.md) · [Study commands](REPRODUCE.md) · [Work log](STATUS.md) · [Research rounds](ROUNDS.md) · [Decisions](DECISIONS.md) · [Related work](RELATED.md) · [Format](FORMAT.md) · [GGML integration](runtime/README.md)

## Held-out token prediction

The 4.5-bit choices improved all three token measures over original and matched NVFP4 at every checkpoint. The 3-bit and 2.5-bit models used fewer bytes and had lower accuracy. In the 1.7B pair, moving from 4.5 to 3 bits saved 302 MB per Safetensors file. The next step to 2.5 bits saved a further 101 MB. These are decimal file sizes. Resident memory and generation speed require separate measurements.

![Changes in top predictions for both 1.7B checkpoints](figures/prediction-changes-1.7B.svg)

See the [full benchmark page](BENCHMARKS.md) for all four checkpoints, comparison letters, uncertainty intervals and public checks. Each prediction uses a reference history. Instruct scores cover only assistant content. Neither task success nor the quality of an entire generated response follows from these numbers.

## Final model selection

The table gives model formats chosen before scoring the held-out benchmarks. The names specify how 32-weight groups encode a scale. Fixed uses the pilot selector range. Wide extends the range within the selector. Page redistributes selector and scale bits within 32 consecutive groups.

| Checkpoint | 4.5 bits | 3 bits | 2.5 bits |
| --- | --- | --- | --- |
| [1.7B Base](results/choices/SmolLM2-1.7B.json) | Wide | Wide | Page |
| [1.7B Instruct](results/choices/SmolLM2-1.7B-Instruct.json) | Wide | Page | Wide |
| [135M Base](results/choices/SmolLM2-135M.json) | Fixed | Fixed | Fixed |
| [135M Instruct](results/choices/SmolLM2-135M-Instruct.json) | Fixed | Page | Fixed |

All six larger models have separate verified GGUF exports. [Transfer statistics](results/transfer.csv) compare refitting the Base procedure to selecting it anew on chat data. [Calibration repeats](results/calibration-repeats.csv) measure variability over independent draws. Use the linked decisions to identify the matching NVFP4 recipe for each rate.

## What changed when each group could use a wider scale?

At 3 bits on the larger Instruct checkpoint, fixed-range groups lost most of the teacher's predictions. Allowing a group to trade sign choices for a wider range recovered much of that loss. A second design lets neighboring groups divide the scale bits between them. The 3-bit dynamic fit passed 36 of 96 generated checks. Matched NVFP4 passed 43 and original NVFP4 passed 38. The chart uses the first 8,192-token calibration draw for both fitting stages. Later recipes and independent repeats determine selection.

![First-draw 1.7B Instruct development scores, including both NVFP4 controls and BF16](figures/range-1.7B-Instruct.svg)

See [1.7B Base](figures/range-1.7B-Base.svg), [135M Base](figures/range-135M-Base.svg) and [135M Instruct](figures/range-135M-Instruct.svg). Reproduce the four charts with `python3 -m paper.range_plot` and check them with `python3 -m paper.range_plot --verify`.

## Try the reference

Use a fresh Python 3.12 environment. The sample below uses the CPU PyTorch wheel. With a matching ROCm installation, install the ROCm PyTorch wheel instead. See [the recorded environment](configs/rocm.lock) and [installation and reproduction notes](STATUS.md).

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -m walshlm.smoke
```

The smoke test creates a tiny sharded Llama locally, saves twelve encodings, removes the source, then checks the reference against decoded BF16. It covers cached forwards, generation and damaged files. It requires no network after installation. To run the full CPU tests, install PyArrow as well and run `bash ci/check.sh`. With a Git checkout, `bash ci/snapshot.sh HEAD` checks the committed tree independently of data caches or working changes.

## Run a packed directory

Supply a directory with `walshlm.json`, `packed.safetensors`, config and tokenizer. These example paths use the preliminary local 135M artifacts. Public model links will be added after evaluation and clean reloads.

```bash
walshlm .local/initial/SmolLM2-135M/w4 --prompt 'A river flows' --new-tokens 24
walshlm .local/initial/SmolLM2-135M-Instruct/pair --chat 'Remember the number 9.' --chat 'Which number?' --new-tokens 24
```

The default CPU reference decodes one matrix at a time. Use `--backend decoded --device cpu` to materialize every projection once in BF16. On supported ROCm hardware use `ROCR_VISIBLE_DEVICES=0 walshlm DIRECTORY --backend triton --chat 'Summarize why leaves change color.'` with an Instruct checkpoint. The CLI reports the selected backend and packed module count. The loader never fetches a base model, imports model-supplied Python or silently falls back from the requested GPU path. Use only a verified directory with known hashes.

## Read the evidence

* [Pilot replay](results/rebuild.log) and [CPU predictions](results/replay-cpu.json) check the starting point.
* [Development comparisons](results/development.csv) include original NVFP4, matched variants and BF16. Filter out rows marked superseded. These scores are used for tuning. The [registry](results/registry.json) records the verified fit IDs.
* Run `python3 -m scripts.audit_public` in a public clone to recompute the three development metrics, selection scores and expected payload sizes and check file digests against the registry. This needs only Python 3.10 or later. It checks the published statistics independently of the fitting and scoring libraries. Repeating inference requires the models and evaluation data.
* The [task preflight](results/task-preflight.json) measures coverage and hashes of prepared examples. The [supplementary screening](results/extra-clean.json) records the cleaned calibration check.
* The [runtime instructions](runtime/README.md) cover the custom GGUF adapter and HIP build. Stock llama.cpp cannot load these experimental files. Software NVFP4 on AMD gives no evidence about native NVIDIA performance.

Code is covered by the [Apache 2.0 license](LICENSE). See [notices](NOTICE.md) for attribution.
