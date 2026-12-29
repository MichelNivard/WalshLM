# Locked token benchmarks

Each model sees the same reference history as its checkpoint’s BF16 teacher and predicts the token that follows. Agreement counts predictions shared with the teacher. Correct counts predictions that match the observed token. Perplexity (PPL) is the exponential of pooled token loss. Instruct scores exclude user messages, role headers and turn terminators.

All rows use the frozen artifacts decoded to BF16. File bits count the complete Safetensors file per unique parameter. Projection bits include the matrix gains. The [format description](FORMAT.md) gives exact payload sizes. Apparent equality after rounding can hide a small size difference.

**Partial results.** This snapshot includes only comparisons completed at all four checkpoints through original NVFP4. Additional runs and paired intervals are pending.

## 1.7B Base

1,007,042 plain-text targets. [Selection](results/choices/SmolLM2-1.7B.json) · [Storage](results/storage/deployment/SmolLM2-1.7B.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-1.7B/decoded/main/bf16.json) | — | 16.0000 | 16.0001 | 4.96225 | 100.00% | 65.21% |
| [Original NVFP4](results/quality/SmolLM2-1.7B/decoded/main/original.json) | — | 4.5000 | 5.1772 | 5.31967 | 89.40% | 64.19% |

## 1.7B Instruct

251,128 assistant-content targets. [Selection](results/choices/SmolLM2-1.7B-Instruct.json) · [Storage](results/storage/deployment/SmolLM2-1.7B-Instruct.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-1.7B-Instruct/decoded/main/bf16.json) | — | 16.0000 | 16.0001 | 2.36628 | 100.00% | 75.25% |
| [Original NVFP4](results/quality/SmolLM2-1.7B-Instruct/decoded/main/original.json) | — | 4.5000 | 5.1772 | 2.49179 | 90.62% | 74.00% |

## 135M Base

1,007,042 plain-text targets. [Selection](results/choices/SmolLM2-135M.json) · [Storage](results/storage/deployment/SmolLM2-135M.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-135M/decoded/main/bf16.json) | — | 16.0000 | 16.0018 | 7.73585 | 100.00% | 59.17% |
| [Original NVFP4](results/quality/SmolLM2-135M/decoded/main/original.json) | — | 4.5001 | 6.9252 | 9.03449 | 82.26% | 56.93% |

## 135M Instruct

250,414 assistant-content targets. [Selection](results/choices/SmolLM2-135M-Instruct.json) · [Storage](results/storage/deployment/SmolLM2-135M-Instruct.json)

| Method | Match | Projection bits | File bits | PPL ↓ | Agree ↑ | Correct ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/quality/SmolLM2-135M-Instruct/decoded/main/bf16.json) | — | 16.0000 | 16.0018 | 3.63769 | 100.00% | 67.36% |
| [Original NVFP4](results/quality/SmolLM2-135M-Instruct/decoded/main/original.json) | — | 4.5001 | 6.9252 | 4.23221 | 82.80% | 64.29% |

## Verify the numbers

The [study lock](configs/locked.json) commits the split checksums, selections and model bytes. Each linked file gives counts and per-item statistics. The checks below use the Python standard library.

~~~bash
python3 -m scripts.audit_lock
python3 -m scripts.token_audit --partial
python3 -m scripts.scoreboard --verify --through original
~~~
