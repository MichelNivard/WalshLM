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
| [Original NVFP4](results/core/SmolLM2-1.7B/original/all.json) | — | **46.80** | 5.3197 | 89.40 | 64.19 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| HellaSwag | 10,042 | 68.81 | 67.69 |
| ARC mean | 3,548 | 60.04 | 59.23 |
| ARC Easy | 2,376 | 73.15 | 72.47 |
| ARC Challenge | 1,172 | 46.93 | 45.99 |
| PIQA | 1,838 | 77.58 | 76.71 |
| MMLU-Pro | 12,032 | 19.38 | 16.23 |
| CommonsenseQA | 1,221 | 43.49 | 42.10 |
| TriviaQA | 17,944 | 36.74 | 31.75 |
| Winogrande | 1,267 | 59.91 | 58.33 |
| OpenBookQA | 500 | 44.40 | 42.60 |
| GSM8K | 1,319 | 30.86 | 26.54 |

## 1.7B Instruct

35,831 prompts per method. [Per-item statistics](results/core/SmolLM2-1.7B-Instruct) · [Selection](results/choices/SmolLM2-1.7B-Instruct.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-1.7B-Instruct/bf16/all.json) | — | **48.82** | 2.3663 | 100.00 | 75.25 |
| [Original NVFP4](results/core/SmolLM2-1.7B-Instruct/original/all.json) | — | **47.26** | 2.4918 | 90.62 | 74.00 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| IFEval mean | 541 | 54.71 | 55.34 |
| Prompt, strict |  | 47.69 | 48.80 |
| Prompt, loose |  | 50.65 | 51.94 |
| Instruction, strict |  | 58.75 | 58.75 |
| Instruction, loose |  | 61.75 | 61.87 |
| HellaSwag | 10,042 | 65.48 | 63.93 |
| ARC mean | 3,548 | 47.68 | 47.05 |
| ARC Easy | 2,376 | 55.09 | 53.83 |
| ARC Challenge | 1,172 | 40.27 | 40.27 |
| PIQA | 1,838 | 74.65 | 74.59 |
| MMLU-Pro | 12,032 | 18.23 | 15.86 |
| BBH mean | 6,511 | 32.72 | 31.73 |
| GSM8K | 1,319 | 48.29 | 42.30 |

## 135M Base

49,711 prompts per method. [Per-item statistics](results/core/SmolLM2-135M) · [Selection](results/choices/SmolLM2-135M.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-135M/bf16/all.json) | — | **32.05** | 7.7359 | 100.00 | 59.17 |
| [Original NVFP4](results/core/SmolLM2-135M/original/all.json) | — | **30.78** | 9.0345 | 82.26 | 56.93 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| HellaSwag | 10,042 | 42.17 | 40.10 |
| ARC mean | 3,548 | 44.46 | 42.06 |
| ARC Easy | 2,376 | 58.96 | 56.40 |
| ARC Challenge | 1,172 | 29.95 | 27.73 |
| PIQA | 1,838 | 68.55 | 66.21 |
| MMLU-Pro | 12,032 | 11.08 | 10.97 |
| CommonsenseQA | 1,221 | 34.32 | 32.76 |
| TriviaQA | 17,944 | 1.84 | 1.20 |
| Winogrande | 1,267 | 51.38 | 50.75 |
| OpenBookQA | 500 | 33.20 | 31.40 |
| GSM8K | 1,319 | 1.44 | 1.59 |

## 135M Instruct

35,831 prompts per method. [Per-item statistics](results/core/SmolLM2-135M-Instruct) · [Selection](results/choices/SmolLM2-135M-Instruct.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-135M-Instruct/bf16/all.json) | — | **30.90** | 3.6377 | 100.00 | 67.36 |
| [Original NVFP4](results/core/SmolLM2-135M-Instruct/original/all.json) | — | **29.65** | 4.2322 | 82.80 | 64.29 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 |
| --- | ---: | ---: | ---: |
| IFEval mean | 541 | 29.95 | 25.94 |
| Prompt, strict |  | 22.55 | 17.74 |
| Prompt, loose |  | 24.21 | 19.96 |
| Instruction, strict |  | 35.49 | 31.65 |
| Instruction, loose |  | 37.53 | 34.41 |
| HellaSwag | 10,042 | 40.48 | 39.12 |
| ARC mean | 3,548 | 37.21 | 35.25 |
| ARC Easy | 2,376 | 44.91 | 42.42 |
| ARC Challenge | 1,172 | 29.52 | 28.07 |
| PIQA | 1,838 | 66.97 | 66.00 |
| MMLU-Pro | 12,032 | 12.06 | 11.77 |
| BBH mean | 6,511 | 28.26 | 27.83 |
| GSM8K | 1,319 | 1.36 | 1.67 |

## Reproduce the page

Run the following command using Python 3.12 from the repository root. It checks the item counts, allowed fields, alignment, task arithmetic, group means and duplicate labels.

~~~bash
python3 -m scripts.suite_page --verify --partial
~~~
