# Notices

The original WalshLM implementation is available under the [Apache License 2.0](LICENSE). The study draws on Michel Nivard's earlier SmolLM2 calibration experiments. Research software, experiment execution and writing include OpenAI Codex assistance. The earlier archive and historical paper PDFs are outside this repository.

The underlying [SmolLM2](https://huggingface.co/HuggingFaceTB) checkpoints are published by Hugging Face under Apache 2.0. The WalshLM model artifacts change the projection representation and fitted values. The evaluation-only [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) weights are separate. No judge weights are included.

The GGML adapter targets [llama.cpp](https://github.com/ggml-org/llama.cpp) under its MIT license. Keep its license when building and distributing modified sources or binaries. The evaluation setup retrieves separately pinned [LightEval](https://github.com/huggingface/lighteval), [SmolLM](https://github.com/huggingface/smollm) evaluation definitions and [FastChat](https://github.com/lm-sys/FastChat) prompts. Their upstream licenses and notices apply. See [related work](RELATED.md) and [input revisions](configs/inputs.json). The repository does not redistribute benchmark prompts, raw corpora or model responses.
