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
| [NVFP4 A](results/core/SmolLM2-1.7B/matched/all.json) | — | **46.99** | 5.2139 | 91.08 | 64.45 |
| [4.5 bits](results/core/SmolLM2-1.7B/4.5/all.json) | A | **48.57** | 5.0096 | 95.42 | 65.04 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 | NVFP4 A | 4.5 bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| HellaSwag | 10,042 | 68.81 | 67.69 | 67.06 | 68.09 |
| ARC mean | 3,548 | 60.04 | 59.23 | 58.94 | 60.08 |
| ARC Easy | 2,376 | 73.15 | 72.47 | 72.22 | 73.32 |
| ARC Challenge | 1,172 | 46.93 | 45.99 | 45.65 | 46.84 |
| PIQA | 1,838 | 77.58 | 76.71 | 77.31 | 77.20 |
| MMLU-Pro | 12,032 | 19.38 | 16.23 | 17.94 | 18.71 |
| CommonsenseQA | 1,221 | 43.49 | 42.10 | 42.92 | 43.24 |
| TriviaQA | 17,944 | 36.74 | 31.75 | 33.63 | 36.03 |
| Winogrande | 1,267 | 59.91 | 58.33 | 57.70 | 58.88 |
| OpenBookQA | 500 | 44.40 | 42.60 | 43.60 | 43.80 |
| GSM8K | 1,319 | 30.86 | 26.54 | 23.81 | 31.08 |

## 1.7B Instruct

35,831 prompts per method. [Per-item statistics](results/core/SmolLM2-1.7B-Instruct) · [Selection](results/choices/SmolLM2-1.7B-Instruct.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-1.7B-Instruct/bf16/all.json) | — | **48.82** | 2.3663 | 100.00 | 75.25 |
| [Original NVFP4](results/core/SmolLM2-1.7B-Instruct/original/all.json) | — | **47.26** | 2.4918 | 90.62 | 74.00 |
| [NVFP4 A](results/core/SmolLM2-1.7B-Instruct/matched/all.json) | — | **47.36** | 2.4638 | 91.61 | 74.22 |
| [4.5 bits](results/core/SmolLM2-1.7B-Instruct/4.5/all.json) | A | **48.55** | 2.3863 | 95.78 | 75.00 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 | NVFP4 A | 4.5 bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| IFEval mean | 541 | 54.71 | 55.34 | 55.19 | 56.27 |
| Prompt, strict |  | 47.69 | 48.80 | 48.06 | 48.98 |
| Prompt, loose |  | 50.65 | 51.94 | 51.02 | 52.50 |
| Instruction, strict |  | 58.75 | 58.75 | 59.47 | 60.43 |
| Instruction, loose |  | 61.75 | 61.87 | 62.23 | 63.19 |
| HellaSwag | 10,042 | 65.48 | 63.93 | 63.67 | 65.11 |
| ARC mean | 3,548 | 47.68 | 47.05 | 46.73 | 47.77 |
| ARC Easy | 2,376 | 55.09 | 53.83 | 53.87 | 55.01 |
| ARC Challenge | 1,172 | 40.27 | 40.27 | 39.59 | 40.53 |
| PIQA | 1,838 | 74.65 | 74.59 | 74.48 | 74.70 |
| MMLU-Pro | 12,032 | 18.23 | 15.86 | 17.15 | 18.30 |
| BBH mean | 6,511 | 32.72 | 31.73 | 32.00 | 32.41 |
| GSM8K | 1,319 | 48.29 | 42.30 | 42.30 | 45.26 |

## 135M Base

49,711 prompts per method. [Per-item statistics](results/core/SmolLM2-135M) · [Selection](results/choices/SmolLM2-135M.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-135M/bf16/all.json) | — | **32.05** | 7.7359 | 100.00 | 59.17 |
| [Original NVFP4](results/core/SmolLM2-135M/original/all.json) | — | **30.78** | 9.0345 | 82.26 | 56.93 |
| [NVFP4 A ★](results/core/SmolLM2-135M/matched/all.json) | — | **31.49** | 8.2269 | 88.21 | 58.15 |
| [4.5 bits](results/core/SmolLM2-135M/4.5/all.json) | A | **31.84** | 7.8923 | 93.24 | 58.87 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 | NVFP4 A ★ | 4.5 bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| HellaSwag | 10,042 | 42.17 | 40.10 | 40.30 | 41.80 |
| ARC mean | 3,548 | 44.46 | 42.06 | 42.36 | 43.78 |
| ARC Easy | 2,376 | 58.96 | 56.40 | 57.15 | 58.29 |
| ARC Challenge | 1,172 | 29.95 | 27.73 | 27.56 | 29.27 |
| PIQA | 1,838 | 68.55 | 66.21 | 67.03 | 68.12 |
| MMLU-Pro | 12,032 | 11.08 | 10.97 | 11.20 | 11.25 |
| CommonsenseQA | 1,221 | 34.32 | 32.76 | 33.42 | 33.74 |
| TriviaQA | 17,944 | 1.84 | 1.20 | 3.47 | 1.45 |
| Winogrande | 1,267 | 51.38 | 50.75 | 51.46 | 51.54 |
| OpenBookQA | 500 | 33.20 | 31.40 | 33.40 | 33.40 |
| GSM8K | 1,319 | 1.44 | 1.59 | 0.76 | 1.44 |

## 135M Instruct

35,831 prompts per method. [Per-item statistics](results/core/SmolLM2-135M-Instruct) · [Selection](results/choices/SmolLM2-135M-Instruct.json) · [Token measures](BENCHMARKS.md)

| Method | Fit | Core mean % | PPL | Agree % | Correct % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](results/core/SmolLM2-135M-Instruct/bf16/all.json) | — | **30.90** | 3.6377 | 100.00 | 67.36 |
| [Original NVFP4](results/core/SmolLM2-135M-Instruct/original/all.json) | — | **29.65** | 4.2322 | 82.80 | 64.29 |
| [NVFP4 A](results/core/SmolLM2-135M-Instruct/matched/all.json) | — | **29.58** | 3.9044 | 88.20 | 66.00 |
| [4.5 bits](results/core/SmolLM2-135M-Instruct/4.5/all.json) | A | **30.53** | 3.7066 | 93.60 | 66.97 |

### Scores by task

| Task % | Prompts | BF16 | Original NVFP4 | NVFP4 A | 4.5 bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| IFEval mean | 541 | 29.95 | 25.94 | 26.42 | 28.02 |
| Prompt, strict |  | 22.55 | 17.74 | 18.48 | 20.15 |
| Prompt, loose |  | 24.21 | 19.96 | 20.52 | 22.74 |
| Instruction, strict |  | 35.49 | 31.65 | 32.13 | 33.21 |
| Instruction, loose |  | 37.53 | 34.41 | 34.53 | 35.97 |
| HellaSwag | 10,042 | 40.48 | 39.12 | 38.94 | 40.27 |
| ARC mean | 3,548 | 37.21 | 35.25 | 35.21 | 36.75 |
| ARC Easy | 2,376 | 44.91 | 42.42 | 42.26 | 44.57 |
| ARC Challenge | 1,172 | 29.52 | 28.07 | 28.16 | 28.92 |
| PIQA | 1,838 | 66.97 | 66.00 | 65.45 | 66.70 |
| MMLU-Pro | 12,032 | 12.06 | 11.77 | 11.39 | 11.79 |
| BBH mean | 6,511 | 28.26 | 27.83 | 27.83 | 28.73 |
| GSM8K | 1,319 | 1.36 | 1.67 | 1.82 | 1.44 |

## Reproduce the page

Run the following command using Python 3.12 from the repository root. It checks the item counts, allowed fields, alignment, task arithmetic, group means and duplicate labels.

~~~bash
python3 -m scripts.suite_page --verify --partial
~~~
