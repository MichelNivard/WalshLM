# Locked token benchmarks

Each model sees the same reference history as its checkpoint’s BF16 teacher and predicts the token that follows. Agreement counts predictions shared with the teacher. Correct counts predictions that match the observed token. Perplexity (PPL) is the exponential of pooled token loss. Instruct scores exclude user messages, role headers and turn terminators.

All rows use the frozen artifacts decoded to BF16. File bits count the complete Safetensors file per unique parameter. Projection bits include the matrix gains. The [format description](FORMAT.md) gives exact payload sizes. Apparent equality after rounding can hide a small size difference.

Each letter denotes one matched NVFP4 treatment within a checkpoint. ★ identifies the validation-selected NVFP4 treatment when present. An NLL row is the Instruct alternative selected for assistant loss alone. Exact duplicate labels share a row.

## 1.7B Base

1,007,042 plain-text targets. [Selection](results/choices/SmolLM2-1.7B.json) · [Storage](results/storage/deployment/SmolLM2-1.7B.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-1.7B/decoded/main/bf16.json) | — | 16.0000 | 16.0001 | 4.96225 | 100.00% | 65.21% |
| [Original NVFP4](results/quality/SmolLM2-1.7B/decoded/main/original.json) | — | 4.5000 | 5.1772 | 5.31967 | 89.40% | 64.19% |
| [NVFP4 fit A](results/quality/SmolLM2-1.7B/decoded/main/matched.json) | — | 4.5000 | 5.1772 | 5.21392 | 91.08% | 64.45% |
| [w4-wide](results/quality/SmolLM2-1.7B/decoded/main/4.5.json) | A | 4.5000 | 5.1772 | 5.00959 | 95.42% | 65.04% |
| [NVFP4 fit B ★](results/quality/SmolLM2-1.7B/decoded/main/matched-3.json) | — | 4.5000 | 5.1772 | 5.19703 | 91.30% | 64.47% |
| [pair-wide](results/quality/SmolLM2-1.7B/decoded/main/3.json) | B | 3.0000 | 3.7655 | 5.44725 | 87.26% | 63.63% |
| [w2-page](results/quality/SmolLM2-1.7B/decoded/main/2.5.json) | B | 2.5000 | 3.2950 | 6.33196 | 80.37% | 61.25% |

## 1.7B Instruct

251,128 assistant-content targets. [Selection](results/choices/SmolLM2-1.7B-Instruct.json) · [Storage](results/storage/deployment/SmolLM2-1.7B-Instruct.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-1.7B-Instruct/decoded/main/bf16.json) | — | 16.0000 | 16.0001 | 2.36628 | 100.00% | 75.25% |
| [Original NVFP4](results/quality/SmolLM2-1.7B-Instruct/decoded/main/original.json) | — | 4.5000 | 5.1772 | 2.49179 | 90.62% | 74.00% |
| [NVFP4 fit A](results/quality/SmolLM2-1.7B-Instruct/decoded/main/matched.json) | — | 4.5000 | 5.1772 | 2.46383 | 91.61% | 74.22% |
| [w4-wide](results/quality/SmolLM2-1.7B-Instruct/decoded/main/4.5.json) | A | 4.5000 | 5.1772 | 2.38627 | 95.78% | 75.00% |
| [NVFP4 fit B ★](results/quality/SmolLM2-1.7B-Instruct/decoded/main/matched-3.json) | — | 4.5000 | 5.1772 | 2.44465 | 92.42% | 74.44% |
| [pair-page](results/quality/SmolLM2-1.7B-Instruct/decoded/main/3.json) | B | 3.0000 | 3.7655 | 2.55389 | 88.68% | 73.45% |
| [w2-wide](results/quality/SmolLM2-1.7B-Instruct/decoded/main/2.5.json) | B | 2.5000 | 3.2950 | 2.92126 | 82.18% | 70.70% |
| [NVFP4 fit C](results/quality/SmolLM2-1.7B-Instruct/decoded/main/matched-nll-4.5.json) | — | 4.5000 | 5.1772 | 2.44923 | 92.21% | 74.45% |
| [pair-wide (NLL)](results/quality/SmolLM2-1.7B-Instruct/decoded/main/nll-3.json) | B | 3.0000 | 3.7655 | 2.55432 | 88.56% | 73.45% |
| [w4-wide (NLL)](results/quality/SmolLM2-1.7B-Instruct/decoded/main/nll-4.5.json) | C | 4.5000 | 5.1772 | 2.38257 | 96.14% | 75.07% |

## 135M Base

1,007,042 plain-text targets. [Selection](results/choices/SmolLM2-135M.json) · [Storage](results/storage/deployment/SmolLM2-135M.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-135M/decoded/main/bf16.json) | — | 16.0000 | 16.0018 | 7.73585 | 100.00% | 59.17% |
| [Original NVFP4](results/quality/SmolLM2-135M/decoded/main/original.json) | — | 4.5001 | 6.9252 | 9.03449 | 82.26% | 56.93% |
| [NVFP4 fit A ★](results/quality/SmolLM2-135M/decoded/main/matched.json) | — | 4.5001 | 6.9252 | 8.22689 | 88.21% | 58.15% |
| [w4](results/quality/SmolLM2-135M/decoded/main/4.5.json) | A | 4.5001 | 6.9252 | 7.89229 | 93.24% | 58.87% |
| [NVFP4 fit B](results/quality/SmolLM2-135M/decoded/main/matched-3.json) | — | 4.5001 | 6.9252 | 8.24688 | 88.15% | 58.12% |
| [pair](results/quality/SmolLM2-135M/decoded/main/3.json) | B | 3.0001 | 5.7413 | 9.24965 | 80.83% | 56.06% |
| [w2](results/quality/SmolLM2-135M/decoded/main/2.5.json) | B | 2.5001 | 5.3467 | 12.23507 | 70.69% | 51.58% |

## 135M Instruct

250,414 assistant-content targets. [Selection](results/choices/SmolLM2-135M-Instruct.json) · [Storage](results/storage/deployment/SmolLM2-135M-Instruct.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-135M-Instruct/decoded/main/bf16.json) | — | 16.0000 | 16.0018 | 3.63769 | 100.00% | 67.36% |
| [Original NVFP4](results/quality/SmolLM2-135M-Instruct/decoded/main/original.json) | — | 4.5001 | 6.9252 | 4.23221 | 82.80% | 64.29% |
| [NVFP4 fit A](results/quality/SmolLM2-135M-Instruct/decoded/main/matched.json) | — | 4.5001 | 6.9252 | 3.90443 | 88.20% | 66.00% |
| [w4](results/quality/SmolLM2-135M-Instruct/decoded/main/4.5.json) | A | 4.5001 | 6.9252 | 3.70661 | 93.60% | 66.97% |
| [NVFP4 fit B](results/quality/SmolLM2-135M-Instruct/decoded/main/matched-3.json) | — | 4.5001 | 6.9252 | 3.91169 | 87.99% | 65.96% |
| [pair-page](results/quality/SmolLM2-135M-Instruct/decoded/main/3.json) | B | 3.0001 | 5.7413 | 4.26415 | 82.76% | 64.16% |
| [NVFP4 fit C](results/quality/SmolLM2-135M-Instruct/decoded/main/matched-2.5.json) | — | 4.5001 | 6.9252 | 3.97510 | 86.76% | 65.52% |
| [w2](results/quality/SmolLM2-135M-Instruct/decoded/main/2.5.json) | C | 2.5001 | 5.3467 | 5.67850 | 72.04% | 58.73% |
| [Selected NVFP4 ★](results/quality/SmolLM2-135M-Instruct/decoded/main/strongest.json) | — | 4.5001 | 6.9252 | 3.90368 | 88.16% | 65.97% |
| [NVFP4 fit D](results/quality/SmolLM2-135M-Instruct/decoded/main/matched-nll-3.json) | — | 4.5001 | 6.9252 | 3.87632 | 88.73% | 66.15% |
| [NVFP4 fit E](results/quality/SmolLM2-135M-Instruct/decoded/main/matched-nll-4.5.json) | — | 4.5001 | 6.9252 | 3.88600 | 88.57% | 66.03% |
| [w2 (NLL)](results/quality/SmolLM2-135M-Instruct/decoded/main/nll-2.5.json) | E | 2.5001 | 5.3467 | 5.37566 | 73.81% | 59.67% |
| [pair (NLL)](results/quality/SmolLM2-135M-Instruct/decoded/main/nll-3.json) | D | 3.0001 | 5.7413 | 4.27053 | 82.75% | 64.05% |
| [w4 (NLL)](results/quality/SmolLM2-135M-Instruct/decoded/main/nll-4.5.json) | E | 4.5001 | 6.9252 | 3.70025 | 93.86% | 67.02% |

## Verify the numbers

The [study lock](configs/locked.json) commits the split checksums, selections and model bytes. Each linked file gives counts and per-item statistics. The checks below use the Python standard library.

~~~bash
python3 -m scripts.audit_lock
python3 -m scripts.token_audit
python3 -m scripts.scoreboard --verify --through complete
~~~

See the [intervals](results/quality-comparisons.csv), [absolute scores](results/quality-main.csv) and [domain, context and secondary panels](results/quality-breakdown.csv). Intervals use 20,000 paired resamples of documents or conversations. The [repeat table](results/calibration-repeats.csv) measures sensitivity to calibration draws separately.

Run `OPENBLAS_NUM_THREADS=1 python3 -m scripts.replay_intervals tokens` with NumPy to repeat every token interval from the public item statistics.

## When the top choice changes

![1.7B prediction changes and three token measures](figures/prediction-changes-1.7B.svg)

![135M prediction changes and three token measures](figures/prediction-changes-135M.svg)

The [counts](results/prediction-changes.csv) separate missed predictions, recovered errors and disagreements that leave both models wrong. The [subset table](results/prediction-subsets.csv) also gives the three metrics by source, teacher confidence, entropy, token position and teacher correctness.
