# SmolLM2 task benchmarks

**In progress.** Each entry covers a complete suite. Missing results are pending. Only checkpoints with a complete BF16 reference are shown.

All results are local measurements on the frozen weights decoded to BF16. The core mean gives equal weight to the nine Base or seven Instruct task groups. ARC averages Easy and Challenge. BBH averages its 27 subtasks. IFEval averages strict and loose scores at prompt and instruction level. Component scores appear separately and do not enter the mean a second time.

GSM8K uses five examples and BBH uses three. Other tasks are zero-shot. IFEval, GSM8K, BBH and TriviaQA score model-generated answers. The other tasks score candidate continuations with the pinned character normalization. [Evaluation protocol](PROTOCOL.md) · [Prompt hashes](results/task-preflight.json) · [Independent prompt checks](results/prompt-check.json)

Fit letters refer to NVFP4 controls within a checkpoint. ★ marks the NVFP4 selection on development data. Duplicate artifacts appear once. PPL, BF16 agreement and next-token accuracy use the separate common-prefix evaluation. Task percentages are specific to their scoring rules.

## 1.7B Base

49,711 prompts per method. [Per-item statistics](results/core/SmolLM2-1.7B) · [Selection](results/choices/SmolLM2-1.7B.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-1.7B/bf16/all.json) | — | **49.02** | 4.9622 | 100.00 | 65.21 |
| Original NVFP4 | — | pending | — | — | — |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| HellaSwag | 10,042 | 68.81 | — |
| ARC mean | 3,548 | 60.04 | — |
| ARC Easy | 2,376 | 73.15 | — |
| ARC Challenge | 1,172 | 46.93 | — |
| PIQA | 1,838 | 77.58 | — |
| MMLU-Pro | 12,032 | 19.38 | — |
| CommonsenseQA | 1,221 | 43.49 | — |
| TriviaQA | 17,944 | 36.74 | — |
| Winogrande | 1,267 | 59.91 | — |
| OpenBookQA | 500 | 44.40 | — |
| GSM8K | 1,319 | 30.86 | — |

## 1.7B Instruct

35,831 prompts per method. [Per-item statistics](results/core/SmolLM2-1.7B-Instruct) · [Selection](results/choices/SmolLM2-1.7B-Instruct.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-1.7B-Instruct/bf16/all.json) | — | **48.82** | 2.3663 | 100.00 | 75.25 |
| Original NVFP4 | — | pending | — | — | — |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| IFEval mean | 541 | 54.71 | — |
| Prompt, strict |  | 47.69 | — |
| Prompt, loose |  | 50.65 | — |
| Instruction, strict |  | 58.75 | — |
| Instruction, loose |  | 61.75 | — |
| HellaSwag | 10,042 | 65.48 | — |
| ARC mean | 3,548 | 47.68 | — |
| ARC Easy | 2,376 | 55.09 | — |
| ARC Challenge | 1,172 | 40.27 | — |
| PIQA | 1,838 | 74.65 | — |
| MMLU-Pro | 12,032 | 18.23 | — |
| BBH mean | 6,511 | 32.72 | — |
| GSM8K | 1,319 | 48.29 | — |

## 135M Base

49,711 prompts per method. [Per-item statistics](results/core/SmolLM2-135M) · [Selection](results/choices/SmolLM2-135M.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-135M/bf16/all.json) | — | **32.05** | 7.7359 | 100.00 | 59.17 |
| Original NVFP4 | — | pending | — | — | — |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| HellaSwag | 10,042 | 42.17 | — |
| ARC mean | 3,548 | 44.46 | — |
| ARC Easy | 2,376 | 58.96 | — |
| ARC Challenge | 1,172 | 29.95 | — |
| PIQA | 1,838 | 68.55 | — |
| MMLU-Pro | 12,032 | 11.08 | — |
| CommonsenseQA | 1,221 | 34.32 | — |
| TriviaQA | 17,944 | 1.84 | — |
| Winogrande | 1,267 | 51.38 | — |
| OpenBookQA | 500 | 33.20 | — |
| GSM8K | 1,319 | 1.44 | — |

## 135M Instruct

35,831 prompts per method. [Per-item statistics](results/core/SmolLM2-135M-Instruct) · [Selection](results/choices/SmolLM2-135M-Instruct.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-135M-Instruct/bf16/all.json) | — | **30.90** | 3.6377 | 100.00 | 67.36 |
| Original NVFP4 | — | pending | — | — | — |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| IFEval mean | 541 | 29.95 | — |
| Prompt, strict |  | 22.55 | — |
| Prompt, loose |  | 24.21 | — |
| Instruction, strict |  | 35.49 | — |
| Instruction, loose |  | 37.53 | — |
| HellaSwag | 10,042 | 40.48 | — |
| ARC mean | 3,548 | 37.21 | — |
| ARC Easy | 2,376 | 44.91 | — |
| ARC Challenge | 1,172 | 29.52 | — |
| PIQA | 1,838 | 66.97 | — |
| MMLU-Pro | 12,032 | 12.06 | — |
| BBH mean | 6,511 | 28.26 | — |
| GSM8K | 1,319 | 1.36 | — |

## Reproduce the page

Run the following command using Python 3.12 from the repository root. It checks the item counts, allowed fields, alignment, task arithmetic, group means and duplicate labels.

~~~bash
python3 -m scripts.suite_page --verify --partial
~~~
