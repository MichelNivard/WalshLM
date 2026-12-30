# Reproducing the study

To review the numbers without any GPUs, run `python3 -m scripts.audit_public` in a checkout. It sums the published statistics over examples, checks the relationship between the generated checks and selection scores, verifies file digests and checks packed costs. See [the CPU instructions](README.md) for the one-command model smoke test. These are separate checks. In particular, re-summing statistics does not regenerate predictions.

## Environment for recomputation

This is a research workload. The two large searches store 72 GiB of indices in total before metadata. Hundreds of fitted models, calibration checkpoints and per-task caches add hundreds of GiB. Keep an eye on host memory, available disk, temperature and VRAM on each card. The measured system uses two discrete gfx1100 devices, each with its own 20 GiB, and a separate integrated GPU. Match [the measured device report](results/devices.json) before comparing speed.

The locked training inputs include Python 3.12.3, the ROCm lockfile and exact dependency bytes. The commands below assume Linux, an existing working ROCm driver, uv, Git, curl and a Bash shell in the project root. The [HIP instructions](runtime/README.md) cover the separate native build. Check the [environment decisions](DECISIONS.md) before changing any pins.

```bash
uv venv --python 3.12.3 .venv
source .venv/bin/activate
grep -E '^(torch|pytorch-triton-rocm)==' configs/rocm.lock > .venv/accelerator.txt
grep -Ev '^(torch|pytorch-triton-rocm)==' configs/rocm.lock > .venv/libraries.txt
uv pip install --no-deps --index-url https://download.pytorch.org/whl/rocm6.4 -r .venv/accelerator.txt
uv pip install --no-deps -r .venv/libraries.txt
python -m scripts.study plan
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export ROCR_VISIBLE_DEVICES=0
```

The plan prints every module invocation through the range ablations. To execute the study, make a clean, separate checkout with a new output directory. This uses the current committed revision and retains the published results separately for comparison. Keep this shell active so the environment still points to the installed interpreter.

```bash
run=$(bash scripts/study_checkout.sh)
cd "$run"
export HF_HOME="$PWD/.local/hf" TRITON_CACHE_DIR="$PWD/.local/triton"
python -m scripts.study download --execute
python -m scripts.study data --execute
```

The download reads [model and corpus pins](configs/inputs.json), [individual corpus checksums](configs/data-files.json), [chat benchmark pins](configs/chat-eval.json) and the [local judge manifest](configs/judge.json). It installs an isolated LightEval reference for prompt and scoring checks. It requires public network access, including the upstream dataset providers. It does not publish anything. If a judge weight download stalls after the smaller files finish, `python -m scripts.judge_ranges` resumes bounded ranges and validates each full shard. The score workers use local files only.

The data phase produces training, development and sealed evaluation inputs. It reconstructs the supplementary overlap audit and repairs affected chat calibration rows before any model selection. For historical comparability the small grid reproduces the uncorrected 16× jobs too. The recheck command explicitly supersedes their run IDs and fits replacements. Use the resulting registry flags when inspecting the numerical tables.

## Fit and compare

For a simple serial replay, keep one discrete card visible. The second card can process independent stages. For example, after the small search, the large search can run while the small grid is training. Each phase is single writer. Finish both grids and the small research phase before the range experiments.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for phase in small-search small-grid small-research large-search large-grid ranges
do
  python -m scripts.study "$phase" --execute || break
done
```

Use `python3 scripts/progress.py --workers` and inspect the private stage records under `.local/logs`. For a graceful stop, create `.local/STOP` and wait for the worker to exit at a checkpoint boundary. Remove the flag to resume. A numbered plan step can be restarted with `python -m scripts.study PHASE --execute --start N`. The stage runner invokes the same individual programs used by the workers. For a particular fit use the lower-level controller below. Resuming a fit completes its weights. Replay its stage step to score it and register the result.

```bash
python -m walshlm.queue status
python -m walshlm.queue resume "$ID"
python -m walshlm.queue verify "$ID"
```

A fresh search has its own completion manifest including timing. Dependent fits can consequently have new IDs even when packed bytes agree. Match the checkpoint, settings, seed and weight digest instead of copying manifests from the published run. Several reduction orders produce different BF16 logits. See [the historical replay](STATUS.md) for the archived CPU comparison. The private pilot archive is unnecessary for fitting the public models.

## Repeated draws and decisions

After the range phase, evaluate both Base tracks before transferring settings to Instruct. The large follow-up first selects which of the two range methods to scale at each rate. The procedure in [the research log](ROUNDS.md) fixes the contrast and the number of draws. The following serial form drains the GPUs between fitting and timing. For concurrent workers, leave both cards idle during every timing stage. Save the contents of `.local/panels` along with the local run directory.

```bash
for key in SmolLM2-135M SmolLM2-1.7B SmolLM2-135M-Instruct SmolLM2-1.7B-Instruct
do
  python -m scripts.advance "$key" || break
  python -m runtime.measure development "$key" || break
  python -m runtime.measure development "$key" --verify || break
  python -m scripts.stability decide "$key" || break
done
python -m scripts.low_rate --selected
python scripts/summary.py
python -m scripts.registry
python -m scripts.audit_public
```

Review all four decisions before freezing. `python -m evaluation.freeze` checks the matched treatments, seeds, eligibility and file contents, and writes the local lock. Commit the lock and the four decision files in the reproduction checkout before any final scores. A changed decision invalidates evaluation. Use a new run for a changed study.

## NVFP4 only

The original reference can be reproduced without calibration. From the project root in the pinned environment, fetch the model snapshots with `python -m scripts.pin fetch`, then run these commands for any of the four checkpoint names.

```bash
key=SmolLM2-1.7B
python -m scripts.initial "$key" nv
python -m walshlm.run ".local/initial/$key/nv" --backend decoded --device cpu --prompt 'A river flows'
```

Compare the SHA-256 of `packed.safetensors` with `artifact` in `results/dev/initial/KEY/nv.json`. The separate [rebuild check](results/nvfp4-preflight.json) covers all four original files and two small matched pilots. Their sources and split arrays were shared read-only. Fit directories and outputs were independent. The final matched controls require the frozen treatment index. They use their own 16-weight blocks and all 126 legal nonzero scale choices. No Walsh selector search is required.


For the final controls alone, start with a clean clone of the locked project in the pinned ROCm environment. Use the separate study checkout and complete the download and data phases above. Restore the published registry and two manifests from the local copies before building. The per-run IDs check the rebuilt inputs. Use the original locked revision for these commands. To limit work to a single treatment, append the checkpoint name and, for example, `--label matched` to both commands.

```bash
cp .local/original-results/registry.json results/registry.json
cp .local/original-locked.json configs/locked.json
cp .local/original-nvfp4.json configs/nvfp4.json
export ROCR_VISIBLE_DEVICES=1
python -m scripts.temperatures card2 scripts.controls build
python -m scripts.controls verify
```

For a direct comparison between two builds, begin in a completed fitting checkout. Run `python -m scripts.controls record` after the freeze to write the index. Commit configs/nvfp4.json, configs/locked.json, results/registry.json, all four decision files and their inputs before creating a second checkout. Use the same activated virtual environment. The script links the source directories, split arrays and stop marker only. It never links fit outputs. Retain the printed path for a restart.

```bash
second=$(bash scripts/control_checkout.sh)
printf '%s\n' "$second"
(
    set -e
    cd "$second"
    export ROCR_VISIBLE_DEVICES=1
    python -m scripts.temperatures card2 scripts.controls build
    python -m scripts.controls verify
)
python -m scripts.control_proof "$second"
```

The comparison checks all declared file hashes and separate inodes for the model outputs. For each fitted control it also verifies the initial event, run specification, all layer state checksums and the per-layer teacher and student activation digests. A different software environment may change BF16 reductions. A mismatch fails this exact comparison.

## Analysis outputs

After the first 135M recovery sweep run the following from the reproduction checkout. The registry and fit-time report should be refreshed after the last replicates.

```bash
python -m scripts.recovery_report
python -m scripts.chat_ablation
python -m scripts.range_changes SmolLM2-1.7B
python -m scripts.range_changes SmolLM2-1.7B-Instruct
python -m scripts.costs
```

The two range reports require the corresponding large follow-ups. For the input reconstruction check, run `python -m scripts.split_proof SECOND_CHECKOUT` in the first work tree after both have completed the data phase. The historical comparison of the preliminary audit recognizes the specific checker revision used before the clean audit was introduced.

To generate file accounting after the frozen exports use `python -m scripts.storage`. The two independent arithmetic checks for the final token and task panels use the Python standard library. Run each after its paired intervals are present.

```bash
python3 -m scripts.quality_tables
python3 -m scripts.quality_tables --verify
python3 -m scripts.task_tables
python3 -m scripts.task_tables --verify
```

Use `python -m scripts.transfer_report` after the four development choices and the full registry update. Compare Instruct refits of the Base recipe with both the chat selection and the assistant NLL selection, at the common prespecified release draw. Recheck with the same command and `--verify`. See the separate `replicates` records in each decision file for the scores across calibration draws.

The generated response tables use the same public checks as the core benchmark tables. After both Instruct judge and rewrite review runs and the paired intervals, use the following commands.

```bash
python3 -m scripts.chat_tables
python3 -m scripts.chat_tables --verify
```

All three arithmetic checks read the public results tree. A missing interval is inapplicable when the denominator is zero. The token columns in the task and generated response tables refer to the primary common-prefix panel at each checkpoint. The original columns always refer to the weight-only NVFP4 reference. On the MT-Bench sheet, order reversals are a subset of disagreements. Invalid votes are counted separately. Category and history results are descriptive. The scripts validate aggregates, coverage, input digests and recorded interval estimates. Recompute the draws from the item statistics via `evaluation.interval_run` in the reproduction checkout. Raw replies and judge text stay local.

After both 1× range panels use `python -m scripts.range_overlap 135M 1.7B` to decode the scale headers of all 24 corresponding packed files and compare the selected positions between Base and Instruct. This is separate from the test of recipe transfer. The conditional Jaccard measure excludes the very large unmarked background. The independent extractor has an exhaustive selector check and page tests in tests/test_overlap.py.

## Frozen runs on two cards

Run from the study environment with both cards free of other compute workloads, the isolated LightEval overlay installed, the local judge weights checked, the two selected native builds available, the four BF16 GGUF templates and their standard comparators prepared, and the decisions and lock committed. The reader for the frozen manifests checks the exact file bytes against Git before any worker opens a final score. In the reproduction tree, preserve the original results under the archived name. Use the same kernel choices as the published run when comparing deployed speeds. Traces measured on another host can differ.

```bash
export LLAMA_TREE=.local/src/llama-range LLAMA_BUILD=.local/range-hip
python -m scripts.locked
python -m scripts.locked --execute
```

The first invocation prints a plan with no side effects. The second runs the remaining test and analysis sequence. No publication credentials are needed. To repeat a portion after a stop, provide phases in order. For example, `python -m scripts.locked quality core chat --execute` runs the common-prefix and task suites. Use `exports deployed judge intervals timing tables` for the other phases. Keep the environment of the HIP build active. For the study machine this includes the paths to the installed rocBLAS and hipBLASLt kernels. The controller adds the isolated Python package directories, limits threads and selects GPU indices in each worker.

- Inspect `.local/locked/PHASE-STEP-DEVICE.log`. A successful worker is followed by a separate check of every receipt. The two independent workers take different jobs. The 7B judge uses only the second GPU. The deployment timing phase reserves both cards.
- Request a checkpointed stop with `touch .local/STOP`. Let the current units finish. To resume, remove your stop file and repeat the interrupted phase and later phases. Keep the private generation answers until the judge and rewrite review have finished. The public statistics exclude answer text.
- The six authored verification fixtures on each 1.7B checkpoint are a small portability test. The locked test sets determine quality. Use `python -m release.checks teacher` and `python -m release.fixture` in the same pinned study environment to produce the baseline rows. To reproduce the environment comparison, run `python -m release.environments generate` once in each CPU stack and then `python -m release.environments compare` in the study environment. The two fixture versions have distinct hashes.
- The release proof checker reads the recorded public and local receipts. After all anonymous downloads and offline replays, `python3 -m release.proof --verify` checks the links to the frozen files and recomputes the scores in results/public-verification.csv. Reconstructing the evidence requires a separate public checkout for `release.anonymous`.

## Audit the calibration choices from public files

In a clone containing results, use the CPU environment for the following checks. No model or corpus download is required. The preview can run before timing and reproduces the checksum of each shortlist.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.audit_public
python -m scripts.replay_choice --preview
python -m scripts.replay_choice --verify
python -m runtime.traces development-SmolLM2-135M development-SmolLM2-1.7B development-SmolLM2-135M-Instruct development-SmolLM2-1.7B-Instruct
```

The selection replay reconstructs eligibility, primary metric, common-seed comparisons, speed ties and the reported frontier from public per-item scores and measured speed summaries. The trace reader independently checks those summaries against nanosecond timings. For partial results pass the completed checkpoint names to the replay. A full board run without `--verify` creates results/calibration-repeats.csv. It records the means and sample standard deviations across draws for each treatment, with both matched and original NVFP4 metrics. The mean of per-draw perplexities describes draw variation. The primary Base ranking uses per-domain NLL. Use the specified release draw for final testing.

After selection, run `python3 -m scripts.audit_lock` using the standard library. The checker verifies the release draw against the registry, ties the labels and matched controls to the published selections, checks metadata and projection costs, and reconciles the test array hashes with the independent data reconstruction if present. It needs no generated answers or test scores. It checks recorded digests. Use the independent reload procedure for the actual weights.

When two labels designate the same packed model, the quality, core and chat schedules run it once. Every such label has its own output file plus an alias in the stage receipt. The schedule verifies equality of the complete frozen entries, including the run and all file digests, and checks that the two jobs have the same checkpoint and split. Identical control rows are repeated labels for one result.

## Judge checks

The judge phase begins with `ROCR_VISIBLE_DEVICES=1 python -m scripts.judge_probe` under the temperature monitor. It rechecks every shard of the pinned local Qwen checkpoint. The authored probes test both turns and both answer orders with and without a reference, then four rewrites with known omissions and additions. The probe records failed judgments as data. It does not choose weights, change prompts or inspect candidate outputs. Use `python -m scripts.judge_probe --inputs` to check only prompt construction with the local tokenizer. Keep the primary MT-Bench analysis separate from these synthetic checks.

## Check the research report and worker progress

From the repository root install the dependencies in paper/requirements.txt with the project environment and provide Liberation Serif, Sans and Mono. The default directory is `/usr/share/fonts/truetype/liberation`. Override it with `WALSH_FONTS` if needed.

```bash
python -m paper.range_plot --verify
python -m paper.dev_book
python -m paper.post
python -m scripts.campaign_status --json
```

The development manuscript and the first part of the post are generated under `.local/paper-draft`. The PDF reader checks page size, the draft label, links to all primary references and the input file hashes. These are development results. They are separate from the end-to-end evaluation. The status reader uses controller plans and receipts. It reports the time since a worker last wrote a log and flags long silences for investigation. It does not expose generated text or benchmark scores. Use `python scripts/progress.py --workers` for pre-selection progress and sensor readings.

## Compare the two attention implementations

After the four development choices, drain both devices and run the two probes in separate Python processes. Set ROCR_VISIBLE_DEVICES before importing PyTorch. The first pair compares synthetic unmasked prefill and cache updates with a chunked FP32 reference. The second probe forces the attention implementation for the same checkpoint and data, including the 3-bit and 2.5-bit choices. It uses the project’s authored reload examples and synthetic long prompts only.

```bash
export ROCR_VISIBLE_DEVICES=1
for setting in 0 1; do
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=$setting python -m runtime.attention_check
done
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python -m scripts.temperatures card2 runtime.attention_models
```

The locked controller sets TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL to 1 only for deployed accuracy and timing. For the primary decoded benchmarks, the judge and other phases it sets 0. Activation of the experimental setting allows PyTorch to choose flash attention for supported cases. It does not force flash attention for arbitrary masks. An attention change can change the next token even when every packed projection is identical. Keep generation provenance with the measurements.

## Audit reported scores and storage during the run

`python3 -m scripts.token_audit --partial` checks all available token rows against the public lock. This includes the document and conversation counts, source mixture, token totals, paired teacher, row statistics and identities of any identical fitted files. Use the command without `--partial` for full coverage. The [benchmark page](BENCHMARKS.md) ends with the exact command to generate and verify the current snapshot. Its readiness depends on the matched controls for every listed rate.

`python3 -m scripts.storage_audit --verify` checks the [container inventory](results/storage.csv) from public receipts. There are 106 entries for 100 distinct file digests. Some control labels share a model. The program checks the file-size identity, the projection and whole-model denominators, all matrix scales, the corresponding BF16 GGUF template and the recorded round trip for each experimental export. Re-executing the storage step in the study checkout also rehashes the binaries. The stand-alone release verification uses freshly downloaded files.

Deployment case records include the attention policy used by the launcher. Set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` before starting Python if running the deployment measurement, quality or verification commands on their own. The performance table checks for a common attention policy, source code and model hash. The ggml path uses its own attention implementation.

For the private timing-cache checks of the development measurements, use the [freeze revision](https://github.com/MichelNivard/WalshLM/tree/85bf53322101f774444c2ddbfc5b6e63570964ed). All four development trace sets use the measurement source at that revision. Timing cache IDs include a hash of the measurement code. The later deployment provenance and sensor changes therefore have different IDs. The public `runtime.traces` commands above can check the original observations from either revision.

## Recompute the locked token benchmarks from public records

Run these in the repository root. Only the last command needs NumPy. The first six use the standard library. The token reader checks item counts, target masks, registered model identities, conditional sums and equality of duplicate artifacts. The interval reader rebuilds the panels from item rows and uses the same sampling engine with the published seeds. It checks every point estimate, bound and valid replicate count. This is a statistical replay and does not run inference.

```bash
python3 -m scripts.audit_lock
python3 -m scripts.token_audit
python3 -m scripts.quality_tables --verify
python3 -m scripts.predictions --verify
python3 -m paper.prediction_plot --verify
python3 -m scripts.scoreboard --verify
OPENBLAS_NUM_THREADS=1 python3 -m scripts.replay_intervals tokens
```

For regenerating the figures and the benchmark page, omit `--verify` from those two commands. The prediction changes table reports how many BF16-correct positions were lost, how many errors were recovered and how many disagreements left both models wrong. The teacher KL uses every 128th primary target. A high-margin change is an argmax flip when the gap between the top two BF16 logits exceeds 0.5. Entropy is in nats. The numeric suffixes of entropy and margin groups give the inclusive upper bound of each bin. Response boundaries are separate from assistant-content scores.

## Audit the deployed inference subset

Run `python -m scripts.test_deployed` with the development data and the CPU build with the two small BF16 GGUF files prepared. This exercises cached one-token updates, shifted positions, streamed teacher statistics, restoration from disk and full-vocabulary comparisons. Run `python -m scripts.locked deployed --execute` after export to measure the final subset on the discrete GPUs. Use `python3 -m scripts.deployment_tables` and repeat with `--verify` to audit the resulting files after the core tasks have finished.

The subset uses seed 104729. Draw three Base documents per domain and length, or eight Instruct conversations per source. Keep all shifted targets and stream 512 inputs at a time with the cache intact. For each model compare perplexity, teacher agreement and true accuracy with the same streamed PyTorch BF16 reference. Separately pool the sum of squared logit differences divided by the summed squared reference logits and report its square root. The margin buckets include their right edges at 0.05, 0.10, 0.25, 0.50 and 1, plus an open upper bucket. A second check replays the first eligible 96-token prefix in full, then with four separate cache updates, and checks the final-only and argmax interface.

Generate eight answers per checkpoint for each of GSM8K and either TriviaQA or IFEval. Instruct adds one example per BBH subtask, a short and a long history per behavior type, one two-turn conversation per MT category and one rewrite per category. These diagnostics use greedy decoding at batch one. Compare digests of the decoded, stop-trimmed replies. Every first prompt must match across engines. A changed answer can change the next prompt. The tables count identical inputs and identical replies separately.

## Count the worker time

Use `python3 -m scripts.campaign_costs core --live` in the working copy for a planning estimate. This uses the median finished duration by checkpoint and task suite, counts each artifact once and subtracts work in progress. It withholds the estimate when a group has no completed run. The two boards can have different speeds and cannot share a last job. Temperatures and the number of generated tokens affect these times.

For a finished campaign run `python3 -m scripts.campaign_costs quality` and repeat with `--verify`. Substitute the stage name for subsequent campaigns. The script rehashes the public output files and accounts for earlier attempts from each restart record. The clock starts at job acquisition and includes model loading, output checks, cooling and any repeated work after a stop. Report summed worker-hours for measured jobs, omitting alias creation and gaps when the campaign was stopped. Two workers operating for one hour contribute two worker-hours. The deployment timing traces measure inference independently.
