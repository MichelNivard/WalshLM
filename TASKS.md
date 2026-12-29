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

## Reproduce the page

Run the following command using Python 3.12 from the repository root. It checks the item counts, allowed fields, alignment, task arithmetic, group means and duplicate labels.

~~~bash
python3 -m scripts.suite_page --verify --partial
~~~
