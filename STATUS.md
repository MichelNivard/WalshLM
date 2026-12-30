# WalshLM work log

## Reproduction

- [x] Pilot replay, matching hashes, end-to-end checks and documented numerical differences. Pilot archive SHA-256 67ffe871c28bef7559adab85de658aad4979f56d2b43f2cf25f6f74969808768. The four recorded commands regenerated all five CSVs byte-for-byte. The archived loader verified 1,260 distinct packed and BF16 hashes in 16 variants after fetch and prepare. See results/rebuild.log, results/replay-cpu.json, results/replay-cuda-0.json and DECISIONS.md. Run scripts/replay.py from the root with the prepared private study. This is historical regression only.
- [x] Device check with scripts/devices.py, see results/devices.json. Both cards passed the FP32 product and explicit BF16 rounding check. Native BF16 drift is documented.
- [x] Protocol frozen before tuning. Input revision manifest in configs/inputs.json.

## Outstanding gates

- [ ] Independent Base and Instruct calibration, iterative research, matched controls and locked evaluation at both sizes.
- [ ] At least 24 primary rows with all three quality metrics, generated benchmarks, paired intervals, bytes, ablations and calibration stability.
- [ ] PyTorch and llama.cpp packed integrations for both variants at all rates with quality, speed and memory.
- [ ] Public GitHub release, six Hugging Face model repositories, model cards, paper PDF and source, and post.
- [ ] Fresh anonymous clone, download and hash verification, offline completion or two-turn chat and fixed evaluation subset on each runtime for all six releases.
- [ ] Final report with measured trade-offs, limitations, links and reproduction commands.

## Restart

Check local processes and logs in the ignored .local directory before resuming downloads. Revalidate each file on restart. GitHub personal identity verified. Hugging Face authentication was absent at preflight. Recheck before any external model write. Do not upload pilot archives, PDFs, raw examples, local paths or credentials.

## Controller

Run `.venv/bin/python -m walshlm.queue status` for current IDs and `.venv/bin/python -m walshlm.queue resume ID` with the original device visibility. Use `verify ID` to rehash the finished manifest and its units. The interruption, restart and corruption tests passed via `.venv/bin/python -m unittest discover -s tests -v`. The first test exposed a duplicate timestamp in event serialization. This was fixed before any research job started.

The public [project](https://github.com/MichelNivard/WalshLM) was initialized at 4bf33f0. It is not a tagged release.

## Small-model engineering

* Both 135M SeedLM control searches finished. The rehashed manifests, payload sizes and times are in results/seedlm-fit.json. Quality remains pending.
* The portable decoder and encoder matched the pilot on 21 matrix checks, covering 9,953,280 weights (results/codec-parity.json). Test command `PYTHONPATH=. .venv-pilot/bin/python scripts/parity.py`. This is a sample, not the entire new fit.
* The native 135M Instruct tokenizer fixture passed explicit and implicit system, assistant start, end and next-token alignment checks. Repeat with the larger tokenizer when available. Predefined 96 generated chat development cases in walshlm/chat.py.

## Initial development checks

Separate 135M Base and Instruct weight-only fits and the paper control are ready in the private cache. Results in results/dev/initial are development measurements, with no matched calibration yet. The initial 135M Instruct BF16 baseline passed 31/32 rewrites and 0/32 each on formatting and memory. Preserve that floor effect and the preregistered primary score.

All four sets of input splits are prepared. results/split-*.json contains counts, removals and checksums. No final evaluation has run. The two Base final sets contribute 1,007,042 next-token positions per checkpoint. Held-out Instruct assistant content totals 250,414 and 251,128 targets respectively.

The actual small-model packed probe found greedy drift for w2 Instruct. Identical-reduction controls in scripts/diagnose.py matched its logits. Positionwise extraction exposed 19 non-negligible w4 rounding differences before the FP64 gain change (results/diagnose-v1). After the fix, all four packed codecs have zero extracted weight differences at or above 1e-10 on both 135M sources, with remaining logit differences documented in results/diagnose-*.json. Performance and quality of the final packed paths remain open.

## Calibration jobs

The layer-checkpointed study entry point is `python -m scripts.grid KEY cross` in the ROCm environment, with one discrete device visible to each worker. Repeating the invocation validates existing results before proceeding to incomplete runs. Worker 0 uses SmolLM2-135M and worker 1 uses SmolLM2-135M-Instruct. The cross comprises 64 recipes each, including matched NVFP4. Re-run the same entry point after interruption to complete both fitting and scoring. Do not mix regenerated dependency hashes.

The local supervisor adopts existing grid workers by working directory and exact job arguments. In the ROCm environment, run `python -u -m scripts.supervise` once for both 135M checkpoints. It checks outputs, restarts missing experiments, continues through objective and chat controls, and reports a ten-minute log stall in each supervisor JSON. Creating `.local/STOP` stops dispatch at the next job boundary. Investigate stalls before restarting. Local unit name on this host is walshlm-small.

The initial public grid snapshot covers 34 verified development fits (18 Base and 16 Instruct). Use `python scripts/summary.py` and `python -m scripts.registry` to refresh results/development.csv and results/registry.json. Selected rows have individual files in results/dev/fitted. These are exploratory numbers. Both first corners are complete. No seed selection, final scoring or release claim follows from these rows. ROUNDS.md records the first adaptive hypotheses.

## Packed runtime probes

Run `python -m runtime.adapt .local/src/llama.cpp` once on the pinned clean checkout, then `bash runtime/build.sh cpu`. The unmodified upstream runtime does not support these files. The GGUF writer consumes a BF16 GGUF template from the matching source and a self-contained packed directory. Example commands are in runtime/README.md. The initial exported files all passed exact round trips (results/gguf-initial.json).

* `python -m runtime.linear_test cpu` checked six layouts and 30 combinations of shape, batch and format (results/ggml-linear-cpu.json). Exact recovery on 12,582,912 fixture weights at the declared near-zero tolerance. Maximum relative RMS across all cases was 4.23e-7.
* `python -m runtime.check cpu` ran a 96-position development fragment per checkpoint, using four cached updates. See results/probe-ggml-cpu-*.json. Logit relative RMS versus Transformers CPU ranges from 1.52% to 3.73%, exceeding the flag threshold on eight of ten paths, including both BF16 models. No top-1 changes above margin 0.5. The tiny samples diagnose drift only. HIP validation is pending.

The pinned HIP build linked the CLI, server, quantizer and benchmark. Direct HIP tests in results/ggml-linear-hip.json matched the reference decoded weights and had maximum relative linear error 3.84e-7. The HIP probes in results/probe-ggml-hip-*.json used 210 ROCm-resident packed projections each and BF16 KV. Eight of ten logit comparisons against Transformers CPU were flagged, including both BF16 checks. The four incremental positions had relative RMS at most 1.15% versus the full HIP prompt. There were no flips above a reference margin of 0.5. The local CLI, plain completion and two-turn chat smoke tests ran (results/ggml-smoke-hip.json). The CLI reply was incorrect and the responses were short or capped. Do not infer generation quality from successful loading.

## First research and scaling checkpoints

Regenerate the layer screens with `python -m scripts.round1 SmolLM2-135M SmolLM2-135M-Instruct`, then repeat with scripts.vectors and scripts.bases. ROUNDS.md explains the local results. At 1.7B, run `python -m scripts.profile_search KEY` followed by `python -m scripts.large_search KEY launch` with one discrete device visible. The latter checks all seven matrices at full width before dispatching or resuming the tiled scan. The measured 1.7B Base profile in results/fullwidth-SmolLM2-1.7B.json used 1,278,216,704 bytes peak allocated and 30.05 seconds summed over the 64 timed compute and return intervals. The elapsed job also includes setup, hashing, persistence and device contention. The first large Base run ID is abf15f43c83bb61a2c9f9478ddd91fb5ba1e40430f765862ebdf90c9c0cc11d9.

## Research worker and development checkpoint

The next verified snapshot covers 64 complete full-model fits. Each row has an immutable job ID, a verified artifact and per-item development statistics. The small Instruct generation score remains at a floor for several families. Report those zeros. The separately fitted 1.7B Base original NVFP4 and BF16 development baselines are also available. All four source manifests now include tensor checks.

Rebuild the additional 135M calibration inputs with scripts.more_data and scripts.teacher_calibration after preparing the primary splits. Check D4x search with scripts.check_vectors. Run `python -m scripts.adaptive KEY r1` for full-model round-one trials. Later mandatory control families are objective-extra, context and Instruct chat-extra. The adaptive worker saves all packed layers and a rolling activation snapshot every six layers. Run scripts.test_adaptive to check restart from a forced exit. The interrupted run replayed two layers and matched the independent teacher, student and packed hashes through layer nine, as recorded in results/activation-replay.json. Partial-depth probes in results/adaptive-probes.json check implementation only.

## Large jobs and locked evaluation preparation

The 1.7B Instruct input passed its upstream SHA-256. Run `python -m scripts.coalesce SmolLM2-1.7B-Instruct` after profiling for the grouped search, ID c7a0ad49b9e566ece5940c738b696174bde33eb0f9b7a30e9b331bc99a6bf110. Local service names are walshlm-large-base and walshlm-large-chat. Watch the scan logs and verify all shards on completion. Run `python -m walshlm.selector_index RUN_ID` after the complete scan to enable the streamed worker. See results/selector-index-*.json for the two small-model fixture checks.

Run `python -m scripts.stream SmolLM2-135M SmolLM2-135M-Instruct SmolLM2-1.7B SmolLM2-1.7B-Instruct` to repeat the eight parity checks and two NVFP4 layer probes in results/stream-probe-*.json. The large NVFP4 reference fits start with `python -m scripts.anchors SmolLM2-1.7B SmolLM2-1.7B-Instruct`. The user service walshlm-anchors runs this serially on the first card. Later matches depend on the selected student treatments. Separate initial large BF16 and original NVFP4 measurements are in results/dev/initial. Use `python -m scripts.trajectory KEY` to check the crossed corners and paired evidence for extensions, and add `--execute` only after all 64 crossed trials verify.

To reproduce the prompt oracle after downloading pinned task inputs and tokenizers, use `python -m evaluation.setup` and `python -m evaluation.preflight` from the ROCm environment. The optional `--verify-only` skips installation and was tested with the local checkout. The cross-check covers 176 prompts, 236 tokenized pairs and 1,100 synthetic scores or scorer calls. IFEval uses the reference scorer directly. The full prompt preflight counted 49,711 Base and 35,831 Instruct prompts with no context truncations. No model predictions were made. See results/prompt-check.json and results/task-preflight.json.

## Calibration correction and additional tasks

Rebuild the supplementary check in order with the following commands after preparing the primary small and large inputs, variants and continuations. The first overlap audit is retained as historical evidence.

```bash
python -m evaluation.auxiliary
python -m evaluation.extra_check
python -m scripts.clean_chat SmolLM2-135M-Instruct SmolLM2-1.7B-Instruct
python -m evaluation.extra_check --clean
python -m scripts.recheck --mark
python -m scripts.recheck --probe
python -m scripts.recheck
```

The corrected 131,072-token 135M Instruct probes each fit one whole layer. The new panel contains 82,064 assistant tokens. Use scripts.recheck.process for subsequent full trials so larger Instruct draws are routed through the updated inputs. The former 24 scores have a superseded flag in the registry and summary, and scripts.trajectory excludes them. The 1.7B matched 1× draws use unchanged prefixes. The two local supervised services for additional fits are walshlm-anchors and walshlm-recheck. The commands to relaunch the latter two on this workstation are `python -m scripts.temperatures card1 scripts.anchors SmolLM2-1.7B SmolLM2-1.7B-Instruct` with device 0 visible and `python -m scripts.temperatures card2 scripts.recheck` with device 1 visible. Check local card names first. The first large Base anchor has ID cbdb1f424f917e6f0bc8737f426150ae524090d066d28680bd2f25457e7c2868.

The second-round screen uses `python -m scripts.horizon SmolLM2-135M SmolLM2-135M-Instruct`. It replays the fixed prefix and two available frozen suffix blocks, separately on calibration and development. Repeat the 16 unit tests via `python -m unittest discover -s tests -v`.

## Large transfer and scoring

The two exhaustive 1.7B searches wrote all 1,536 and 384 tiles. Check verification separately. The service walshlm-indexes runs `python -m scripts.index_scans BASE_RUN_ID INSTRUCT_RUN_ID`. After indexing, walshlm-promote runs `python -m scripts.temperatures card2 scripts.promote SmolLM2-1.7B SmolLM2-1.7B-Instruct` with GPU 1 visible. It checks full-width teacher features on Q and down at layers 0, 12 and 23 before fitting either checkpoint. The same code passed all 66 projection checks in results/transfer-SmolLM2-135M.json using layers 0, 15 and 29. Both first-round panels finished. The second round and added controls are scheduled under walshlm-research with `python -m scripts.temperatures card2 scripts.research SmolLM2-135M-Instruct SmolLM2-135M`.

Evaluation is locked. The command `python -m evaluation.freeze` requires all four decision files and calibration-draw evidence. Commit these and configs/locked.json before running evaluations. The check fails without these inputs. The scorers are tested with `python -m scripts.test_tokens cpu`, `python -m scripts.test_inference cpu` and `python -m scripts.test_chat_run cpu`. Substitute cuda on ROCm. Use the evaluation package paths from evaluation/setup.py for tasks. The chat test verifies all auxiliary inputs and both orders of the pairwise judge with synthetic answers. It uses only development prompts for real generation.

## Transfer and package checks

The two large scan manifests verify 50,331,648 groups in 168 projections apiece. Both per-rate indexes passed digest checks. See results/search-complete-*.json, results/selector-index-*.json and results/transfer-*.json. The first large Base w4 pilot ID is 1c4a96ff07de052885bc5afd92773575f18be2cd22c34b58b5eb1de21729ce90.

The registry can reuse prior verification records for progress snapshots via `python -m scripts.registry --incremental`. The current snapshot includes 125 independently fitted records with 24 superseded. Do a full verification before freezing. For device pressure, use `python -m scripts.pace_grid card1` and `python -m scripts.pace_grid card2` alongside the primary grid. They monitor only the exact project grid children. Check the per-worker service logs and read-only temperatures. An Instruct 135M nonlinear NVFP4 fit was saved before pausing walshlm-research to free memory for the first 1.7B pilot evaluation. Check the service before relaunching with the earlier command. ID 53827bb252ac3b619ceb253caca9bfb51fa2741200c1945c9222308cd3c0d267 has 30 committed layers.

Run `python -m scripts.multilayer probe SmolLM2-135M` to repeat the two first-layer downstream checks. For the full screens use `python -m scripts.multilayer screen SmolLM2-135M SmolLM2-135M-Instruct`, then use the same command with `fit` in place of `screen` for the whole-model trials after round two. Run `python -m scripts.allocate SmolLM2-135M SmolLM2-135M-Instruct` for the separate charged mixed-rate ablation.

Run `python -m walshlm.smoke` without any checkpoints. An isolated wheel build passed the smoke test in the pilot environment on CPU without Triton. The CLI completed a prompt with the initial Base w4 and a two-turn conversation with the initial Instruct pair on CPU. The 17 unit tests passed locally via `bash ci/check.sh`. The workflow definition is in ci/cpu.yml pending the account's workflow publication scope. The code itself can be published with existing project access.

## Calibration cross and group scales

All 64 Base runs at 135M finished on the first calibration draw. See results/trajectory-SmolLM2-135M.json for contrasts, interactions and prespecified extension decisions. The Instruct table is provisional until the 24 corrected trials are complete. Run `python -m scripts.trajectory SmolLM2-135M --execute` to fit pending extensions, repeating for Instruct when its corrected cross is complete. Repeat the small Base w2 calibration contrast with `python -m scripts.draw_check` on GPU.

See FORMAT.md for two additional byte layouts. For each checkpoint use `python -m scripts.tails KEY`, then `python -m scripts.wide_check KEY`, `python -m scripts.wide_gpu KEY`, `python -m scripts.variable KEY` and `python -m scripts.page_gpu KEY`. All 648 group cases and 144 complete pages have GPU and CPU results. The fixed range first-layer 1.7B Base job e83a840ed reduced the O fit objective to 36.97 from 30,617.26 in 1c4a96ff0. The whole-model runs use `python -m scripts.wide_fit wide KEY` and `python -m scripts.wide_fit page KEY`. Each fitted model remains a candidate.

The 19 local unit tests passed. The smoke test now includes 12 formats and 168 projections. Both `python -m scripts.test_ranges cpu` and `python -m scripts.test_ranges cuda` passed. The new formats passed packed PyTorch layer checks, including the three kernel variants and all bitmap populations. Both lower-memory scoring checks passed as well. No end-to-end speed claim is based on these checks.

The user services walshlm-ranges, walshlm-second, walshlm-curves and walshlm-third run `python -m scripts.follow STAGE` with the corresponding suffix as STAGE. Set ROCR_VISIBLE_DEVICES to 0 for ranges, curves and third, and 1 for second. They use scripts.temperatures and wait for prerequisites. Check logs in the private logs directory, service state and prerequisites before resuming the same command. Do not start a duplicate. Pending or waiting services are not evidence of completed measurements. The earlier Instruct corrections precede the second round. The range schedule includes both sizes and both variants.

## Completed small crossed panels

All 128 primary cells have valid scores including 24 corrected chat fits. Run `python -m scripts.trajectory SmolLM2-135M SmolLM2-135M-Instruct` to update the two paired development reports without fitting. 12 Base and 7 Instruct 32× fits were triggered. The follow-up worker checks device headroom before each extension and runs one layer as a memory and input check before proceeding to a 64× arm. The second round resumed the previously saved calibration job, then scored it in full.

Range candidates and matched controls can be compared using `python -m scripts.range_report KEY`. The two 135M whole-matrix allocation reports are available. For descriptive screen correlations use `python -m scripts.link_scores KEY`. The results are snapshots as new arms finish. Use `python -m scripts.candidates` to generate a private provisional ranking and check matched treatments. This preview omits the latency tie-break and cannot open final evaluation. The original, matched and BF16 scores remain in the corresponding development table.

The standard GGUF files have been produced for all four sources. Repeat with `python -m runtime.conventional standard KEY`. For the importance-weighted baselines use `python -m runtime.importance cpu KEY` for small models and cuda in place of cpu for large, then `python -m runtime.conventional importance KEY`. The small-model conversions finished. The large ones are in progress. For exact-length CPU timing plumbing tests use `python -m scripts.test_latency` and `python -m runtime.benchmark fixture SmolLM2-135M-Instruct`. These CPU tests carry no GPU speed claim.

## Group ranges and deployment checks

All twelve 135M wide and page fits have been scored. The first large Base wide fit is d438ac406dd8c7fd2d2792eeaeb1af01ecf13d2a328137ceaa2f195959bb8772. Its Instruct counterpart is a24e8fc31b6b1849860bac8db64927c1e05bfa3a3507027dae263a234b16832e. Both use a separate search and teacher. The large results are still accumulating. See results/range-quality-*.json. The two new waiters, walshlm-short and walshlm-draws, run scripts.secondary short and scripts.secondary draws respectively on device 1. They await the large pilot and small chat dependencies before scheduling more fits.

The expanded HIP and CPU linear suites each verified 75 cases including the 135M query and key permutations. All 31,457,280 identity-probe weights per suite passed. Maximum relative RMS was 4.30e-7 for CPU and 3.65e-7 for HIP. Repeat with LLAMA_TREE and LLAMA_BUILD set for the expanded build. Run python -m runtime.qualification ARCH KEY TAG ... for the common-prefix and cache checks. The first 3-bit Instruct Triton cache check registered a 2.11% relative RMS flag for batch four. The test detected no changed token at margin above 0.5. Keep the numerical checks distinct from performance runs.

Both personal publishing identities now match. The Hugging Face login is OAuth. The identity endpoint omitted the write scopes. All six proposed model names were unoccupied when checked. Confirm at creation and again before upload. No model repositories have been published. The GitHub workflow scope remains unavailable. Retain the CPU workflow template and the checks against a clean Git tree.

The measured 1.7B importance-weighted baselines at both checkpoints use 2.4883, 3.0234 and 4.5000 projection bits, with BF16 embeddings. The two-card 135M Instruct pilot now places 105 projections on each card in both runtimes. See results/qualification. The two CPU and HIP linear probes use 15 storage types including three explicit rotary order variants. The role of the 719 extended groups is being tested separately because 15,288,826 ordinary payloads also changed. Run python -m scripts.intervention census KEY for the payload census and replace census with measure for the reciprocal diagnostics.

The same trajectory worker is now running the 32× Base extension. The first draw can be inspected with python -m scripts.stability preview KEY. The plan and decide subcommands require completed panels. Use scripts.replicate panel with the resulting JSON, followed by runtime.measure development KEY on idle devices and scripts.stability decide KEY. Use scripts.stability transfer BASE_KEY and scripts.replicate panel on that transfer file before making the corresponding Instruct decision. The separate deployment schedule requires the committed selection.

## Reciprocal checks and new kernel candidates

Both reciprocal Base interventions finished. The walshlm-intervention-chat service runs scripts.secondary range-chat on the first card. Both new 135M calibration draws passed scripts.aux_validate. Prepare them with python -m scripts.aux_draws SmolLM2-135M SmolLM2-135M-Instruct, then substitute scripts.aux_validate. The 14 checks include equal input tokens before and after segmenting a long example and byte-identical 32× prefixes of each 64× sample.

The full 135M CPU model checks for both variants are in results/qualification. The largest flagged margin is investigated in results/drift-SmolLM2-135M-pair-page.json. Run python -m runtime.drift SmolLM2-135M pair-page with the expanded tree. The new isolated gfx1100 probe uses python -m runtime.probe_build followed by python -m runtime.probe check. It passed 288 checks on 84 cases, with largest relative RMS 2.07e-5. The split dot products and 32×32 and 32×64 prefill tiles still need idle-card profiling. See [AMD's wave32 fragment description](https://gpuopen.com/learn/wmma_on_rdna3/) for the matrix instruction layout. The compiled probe is separate from the deployed implementation.

Both large 4.5-bit development exports passed the GGUF round trip. Reproduce these format checks with python -m runtime.bundle --preflight SmolLM2-1.7B SmolLM2-1.7B-Instruct. The exports remain private. All final scores and public model uploads still depend on the locked decision. To run the local CPU check, use bash ci/snapshot.sh HEAD. The project maintainer can then use bash ci/report.sh after publishing that exact commit to report the result via the [commit status API](https://docs.github.com/en/rest/commits/statuses).

## Range contrasts and release rehearsals

The first large 3-bit Base wide fit and both Instruct interventions are recorded in ROUNDS.md. The extended group count was 1,776 of 50,331,648. This is development evidence. Use python -m scripts.range_report SmolLM2-1.7B SmolLM2-1.7B-Instruct as each new pair completes. After both range formats finish at all three rates run scripts.range_scale plan, fit and verify with each large key before stability selection.

The pinned-tokenizer CPU CI at commit 0336cb7425d47c741ca36d3cb58ce4235082551a ran 21 tests with no skips and its GitHub commit status was accepted. The development prefix test python -m scripts.test_deployed passed on both small checkpoints, including recovery from the recorded per-document rows. The deployed sample is defined in DECISIONS.md. Run python -m evaluation.deployed KEY after committing the freeze and converting the selected payloads.

For local 4.5-bit package tests, first generate teacher fixtures with release.verify.make_teacher and use python -m release.prepare "$(git rev-parse HEAD)" --preflight. With HF_HUB_OFFLINE=1 run python -m release.verify FOLDER BACKEND RESULT_JSON and append the binary directory for either ggml backend. The private development packages use the preflight GGUFs. Both decoded CPU candidates completed six token probes and either a completion or two successive chat turns with network access disabled. Public release verification remains open.

## Stability workers and preliminary reloads

All 16 additional 135M Instruct chat conditions and all 20 small context comparisons finished. The 135M Instruct 3-bit assistant-only fit produced 17 successes versus four for the hybrid under otherwise identical settings. Assistant perplexity was 3.588 versus 3.458. See results/development.csv for the full metrics and controls. The 1.7B Instruct 4.5-bit raw prose-only pilot scored 39 successes with 2.036 perplexity, 87.08% agreement and 78.61% accuracy. The chat pilot scored 41, 2.086, 86.36% and 77.91%. All are development results.

Run python -m scripts.advance KEY on a single selected GPU for each board. Services walshlm-advance-small and walshlm-advance-large plus their -chat counterparts wait for the remaining grids. They verify the panels and exit before latency measurement. They hold no model while waiting. The Instruct services require a completed Base choice for transfer. Use runtime.measure development KEY on idle GPUs followed by scripts.stability decide KEY. See evaluation/interval_run.py for the paired estimates and tests/test_bootstrap.py for synthetic checks of ratios, clustering and aggregation.

Both 1.7B 4.5-bit development packages passed all four local smoke tests. See results/rehearsal. All 168 projections were resident on ROCm in each HIP test. The four paths returned the same generated IDs on both chat turns and three distinct continuations for the Base prompt. Run python -m release.checks teacher to generate source fixtures, then prepare the preflight packages and run release.verify as above. Results in results/chat-fixture-cuda.json cover the ROCm chat test with artificial replies, 320 ordered comparisons and three development fixtures. No locked scores were used. The anonymous release check and upload commands have only received offline fixture tests so far.

## Large pilots and preflight checks

All 15 first large pilot fits and seven large NVFP4 fits finished. The 135M Base trajectory yielded five extensions to 64×. The services walshlm-short and walshlm-draws run scripts.replicate short on the large checkpoints and scripts.draw_check on the small Base calibration contrast respectively. Use python scripts/progress.py --workers to identify active jobs and inspect heartbeats, and python -m scripts.range_report SmolLM2-1.7B SmolLM2-1.7B-Instruct after each new group of full range fits. See ROUNDS.md for development contrasts.

At this checkpoint the HF account identity check succeeded. No public model uploads have occurred. The draft evaluation dispatcher is evaluation.campaign. Its workers require the completed freeze. The draft factual review is evaluation.rewrite_review. A local judge download is in progress with python -m scripts.judge_ranges. The additional Triton tile checks passed 130 cases with python -m runtime.triton_profile check. The tile measurements and final speed comparisons require otherwise idle cards.

## CLI checks, arithmetic audit and low-rate diagnostics

All six large wide pilots finished on the first calibration draw. The large dynamic runs use scripts.wide_fit page on both large keys. Run python -m scripts.low_rate for the two small pilot warm starts. Repeat with --selected after development selection. See ROUNDS.md and results/low-rate-pilot-*.json. Run python -m scripts.short_draws plan, execute and verify to repeat the smaller Instruct 32 vs 128 contrast on all draws. The local waiting service is walshlm-short-draws.

Both large preflight GGUFs passed CLI and authenticated loopback server tests on HIP and CPU. Run python -m runtime.release_smoke hip --preflight with one visible card, then substitute cpu. Results are in results/interfaces/rehearsal. All first answers matched between CLI and server within each backend after trimming whitespace. The server used the native inputs in both chat turns. Both answers terminated naturally on CPU and GPU. Final release checks omit --preflight. The checks verify interfaces separately from benchmark quality.

The CPU workflow now includes python -m scripts.audit_public to independently recompute the public development results. It checked the 349 fit records from d0f9dd6, including the 24 excluded runs. The public GitHub commit status for that tree also passed.

## Calibration and kernel diagnostics

All six large 32-selector pilots are complete. Both small third-round screens and supplementary step-size checks finished. See ROUNDS.md, results/multi-screen-*.json and results/gradient-screen-*.json. The first large dynamic fits at 4.5 bits are complete for Base and Instruct. For the storage and squared-error audit run python -m scripts.range_census KEY after scripts.range_report. The input file inventory is configs/data-files.json. Use python -m scripts.materials verify in a prepared checkout.

The pre-cache source access checks passed 135 cases. The profiler returned zero counts on a known transfer while the GPUs were in use. See results/hip-source-traffic.json and results/traffic-counter-busy.json. Repeat runtime.counters idle and run both tile profiles before applying runtime.tuning. All clocks and power settings remain at system defaults.

## Independent NVFP4 pilots and repeated draws

Two independent 135M matched pilot refits reproduced the original fit bytes, including all 60 layer files and both teacher and student state checksums. The four original NVFP4 packages also rebuilt exactly. See results/nvfp4-preflight.json. In a separate local checkout use scripts.controls record --preflight in the source run, copy the private preflight control index, share only model and split inputs, then run scripts.controls build --preflight --label original for all four and --label cross-00 for each small model. Run python -m scripts.control_proof SECOND_CHECKOUT --preflight from the first checkout. These are control rebuild checks. Public release verification is still outstanding.

Both repeat panels finished. ROUNDS.md and the draft figure source in paper/draws.py cover the direction reversals. The development range trials for the large Base model are complete. See results/range-plan-SmolLM2-1.7B.json for the follow-up. For the ordered study plan and a separate output tree see REPRODUCE.md. The new stage dispatcher has passed plan and checkout checks. Its individual modules have run in the study, while a second full campaign through the dispatcher remains untested.

## Split replay and range comparisons

A second checkout at e3975e6 rebuilt the data from pinned sources using scripts.study data --execute. All 44 array and index pairs and 20 reports matched byte for byte. The original, pre-cleaning audit also agreed except for the expected checker version. The clean audit was identical. See results/split-reproduction.json and run python -m scripts.split_proof SECOND_CHECKOUT. This is separate from the anonymous model download test.

The first wide and dynamic fits are complete at all four checkpoints. The 1.7B follow-ups use scripts.range_scale. Run python -m scripts.range_changes KEY after each follow-up to compute the paired contrasts. See ROUNDS.md. Run python -m scripts.costs after refreshing the registry to summarize fit timing, including excluded fits. The outstanding benchmarks remain sealed.

## Timing preparation and accounting checks

The 1.7B Base 4× comparisons are complete. See results/range-changes-SmolLM2-1.7B.json. Prepare the separate Instruct follow-up using scripts.range_scale plan and fit. The local service walshlm-chat-range starts it before the Base decision. The advance services serialize any outstanding follow-up work. Neither transfer nor final testing can bypass the required decisions.

The development file audit with python -m scripts.storage --preflight verified 74 files spanning all four checkpoints, both 1.7B GGUF pilot exports, and all 24 conventional quantizations. The reports in results/storage/development retain a null where no corresponding draft export was checked. After freezing and bundling use python -m scripts.storage for the final files. Use python -m scripts.quality_tables followed by the same command with --verify after collecting token intervals. The latter checker needs only the public data and the Python standard library. It has passed synthetic checks. See DECISIONS.md for the two sampling fixtures and their batch effects.

## Third round completed

All 24 full-model recovery fits are complete. Run python -m scripts.recovery_report and python -m scripts.chat_ablation. The 135M Base shortlist comprises two 4.5-bit candidates, one at each lower rate, and three NVFP4 fits. The larger Base shortlist comprises three candidates and two NVFP4 fits. The local advance services undertake the remaining independent draws. The new task-table checker has passed artificial multiple-choice, generation and IFEval cases. Actual locked results are still outstanding.

The CPU audit and recovery evidence is described in DECISIONS.md. Run python -m scripts.test_tokens cpu with two OpenMP threads in the study environment. Use a separate output directory for comparisons with the pilot environment. See paper/refinement.py for additional plots, including the 4× calibration contrast.

## Independent draws and verification tools

The Base development panels are running their independent repeats. A spare worker may take distinct large chat treatments from the end of the range list after the small Base repeats are verified. The regular worker still checks all files. Both devices must be idle for the kernel profiles and development timing. The collector for selection transfer has checked matching signatures and distinct Instruct weight files at each rate on the common development pilot. The synthetic chat checks include missing MT turns, all 16 combinations of votes, null denominators, JSON eligibility and pooled rewrite counts. Final outcomes remain outstanding.

## Range locations and timing handoff

The 135M Base panel verified seven treatments on each of seeds 1729, 3253 and 5051. The large Base repeat panel and the Instruct range comparisons continue. The private command sessions for the idle profile and for the chat follow-up analysis exited with status 143 before their dependencies finished. Restored both waiters as user services. No measured jobs were interrupted. On the study workstation use the user service list to check walshlm-idle-profile, walshlm-chat-report and walshlm-base-timing, and inspect their matching log names. The timing sequence checks profile receipts, builds the selected dispatch, compares it against the probe and oracle, repeats the identity tests, measures and verifies both Base development panels with Triton v2, then runs the two separate Base decisions. The Instruct services require those decisions before they refit transferred recipes. Keep the final score gates closed until all four selections are committed.

The new paper sections in paper/locations.py and paper/systems.py cover the per-group census, the timing design, measured storage, operand loads and a CPU margin diagnostic. Check them with the paper environment before including them in the complete report.

## Base replicate coverage

Both panels validated. The 135M panel covers seven treatments with three independent draws. The 1.7B panel covers five treatments with two draws. Three repeat IDs for the larger Base methods begin 2d192b8e9c, 37ac06138b and cac426b3c3. The second-draw NVFP4 controls begin 8b980ab560 and 6fa55fcb14. Both Instruct panels wait for Base timing and selection before transferring the recipes. The Instruct timing service waits for both Instruct verification files.

The frozen-study controller has passed its 34-step dry run and schedule tests. The release proof checks passed on draft data, including deliberate damage to arithmetic, projection coverage and the number of turns. These checks do not substitute for the full execution or the separate public clone. See REPRODUCE.md and DECISIONS.md for the teacher version check.

## Large dialogue follow-ups and dispatch

Verified all nine 1.7B Instruct range contrasts and all associated NVFP4 controls. The final hybrid fit starts 7c7218f04c. See results/range-followup-SmolLM2-1.7B-Instruct.json for the mapping and ROUNDS.md for the effects. The two Instruct services now wait for their own Base selection to run recipe transfer. The service walshlm-draw-spare may run the last pending large dialogue repeat on card 1 once the small dialogue panel verifies. A blocking lock on the checkpoint, method and seed covers fitting, scoring and publication of each result. The ordinary worker rechecks every treatment, including any from the spare queue.

## Packed kernel verification

Run `python -m runtime.tuning --verify` and `python -m scripts.tile_stats --verify` from the study checkout. Both checks passed. Both builds completed, and each set of 210 deployed outputs matched the selected probe exactly on fresh operands. Maximum relative RMS against independent dense products was 0.00002384 in HIP and 0.002107 in Triton. All 75 additional GGML linear checks passed including 15 identity cases. See results/dispatch-hip.json, results/dispatch-triton.json and results/ggml-linear-hip-selected.json. CLI kernel 3 uses those tables. Predeclared development timing uses version 2. First Base timing case 5940f34c37 started after the GPU correctness checks. Model timings and the final task matrix remain pending.

## Base decisions and Instruct restart

Both Base decisions and both timing reports are in results/choices and results/timing. Independent replay from the public statistics with `python -m scripts.replay_choice SmolLM2-135M SmolLM2-1.7B` recovered the same shortlists and every field of the decisions, covering 164 eligible recipes on the small board and 23 on the large one. The standard library trace reader reproduced all twelve timing summaries. The Instruct choices and locked scores are pending. The 1.7B Base decisions choose w4-wide, pair-wide, w2-page at decreasing rates with A and B both 4×. The 135M Base decisions choose w4, pair, w2 with A and B both 16×. Both include separate NVFP4 controls for the raw and normalized objectives.

After both Base decisions the operating system put both GPUs into runtime suspend. Reading the temperature sensors returned EBUSY, so both new transfer processes stopped before starting any fit. A normal ROCm client verified a 16-element sum of 120 on each card. Both sets of sensors returned measurements and both workers restarted. The small transfer panel verified and repeat 08e12193c8 completed. The larger worker rechecks its cached probes before transfer. No power or driver settings were changed. For future launches the thermal supervisor retries a suspended device with the same small calculation, then requires actual readings. The status command leaves suspended cards idle.

The user services walshlm-advance-small-chat and walshlm-advance-large-chat handle transfer and repeat fitting. The Instruct timing and selection service waits for both panels. The development-check service waits for all four choices before rereading every fit and regenerating the transfer comparison. The attention-check service waits for all development timing before probing the ROCm attention workspace with synthetic inputs. Neither service opens test scores.

## Controlled Instruct transfer

First-draw 1.7B Instruct transfers 568f2417a0, 78584ca089 and b2527eb76a all finished. The large panel has twelve treatments including controls and is now repeating on seed 3253. The 135M panel advanced to its third draw. The current public snapshot contains 501 fitted runs including 24 superseded rows. The [group range plots](figures) compare all four checkpoints, with the same metrics checked against the public records. The development PDF can be rebuilt with `python -m paper.dev_book`. Its automated inspection includes input hashes and reference link coverage. The updated 35-step plan includes a local judge calibration check on original examples. No locked scores have been computed.

## Small Instruct stability and independent checks

The 135M Instruct panel verified all 16 treatments on three draws. Both GPUs now run second-draw 1.7B Instruct fits, including 39fe7135c4 and bdf4f0eb7f. The first four of twelve additional runs have scores. Check the two service logs for the last completed layer, and the two panel verification files before timing. The judge download has verified three of four shards. The last shard is resuming with bounded range requests. The locked test campaign still awaits the two remaining decisions.

The wheel built in an offline environment passed all twelve tiny-model encodings and both installed CLI examples on the small models. On both Base panels, the standard-library file checks in scripts/audit_lock.py recovered 1,007,042 targets across two domains per checkpoint, the eight comparison labels and seven distinct entries. Tests rejected changed calibration seeds, altered control settings and swapped test index hashes. The full command runs automatically in the CPU checks once configs/locked.json exists. See REPRODUCE.md for a separate rebuild of the frozen NVFP4 controls.

## All four decisions and artifact lock

All 523 registered runs were reverified from disk including their layer checkpoints and packed files. There are 499 active fits. Independent public selection replay recovered the same choices at all four checkpoints, with 40 distinct repeated treatments. The standard library trace reader rebuilt all 40 development timing summaries. See results/choices, results/transfer.csv, results/calibration-repeats.csv and results/timing/traces. Rebuilding the development edition now checks 36 pages and 102 input hashes. See REPRODUCE.md and DECISIONS.md for the SDPA and judge controls.

The canonical study digest is `f483838b744c382d8fa1deaba28786f0fb761086e97541f9de1bbe36ba1f0862`. Run `python3 -m scripts.audit_lock` to validate it against the public evidence. The lock binds 41 labels to 38 distinct entries across four checkpoints. Both Base checkpoints have 1,007,042 primary targets. Instruct has 250,414 targets at 135M and 251,128 at 1.7B. The corresponding control index is configs/nvfp4.json. This checkpoint precedes the first final quality score.

Next run `python -m scripts.locked quality core chat --execute` with the study environment active. The local service name is walshlm-locked. Inspect receipts with `python3 -m scripts.campaign_status`. The two-card timing and paired interval suites follow the primary benchmarks. The six public models, independent reloads, final PDF and technical post are still pending.

## Public lock and first benchmark rows

The [freeze commit](https://github.com/MichelNivard/WalshLM/commit/85bf53322101f774444c2ddbfc5b6e63570964ed) and its CPU check were verified on GitHub before the first score. Both discrete GPUs are running the locked campaign. See [the benchmark page](BENCHMARKS.md) for all four BF16 and original NVFP4 comparisons on primary targets. The pinned controller checks the result hashes before moving on. A separate CPU job waits for all 82 token receipts to verify before computing the token intervals. The queue includes NLL alternatives and additional control labels. The benchmark page only advances a rate after the complete set of comparisons at that rate is available.

All 34 distinct compressed exports passed a byte-level round trip. The five export steps including storage accounting and the BF16 and NVFP4 reference fixtures completed offline. See results/bundles, results/storage/deployment, results/storage.csv and results/fixture. A separate checkout of the freeze commit regenerated all four original NVFP4 files with the pinned hashes. The separate fitted rebuilds still require GPU time. The primary task scores, release packaging and anonymous tests remain pending.

## All four 4.5-bit choices on final prefixes

The four BF16, original NVFP4, matched NVFP4 and 4.5-bit score sets now pass the public item-level audit. See [the full precision and 4.5-bit comparisons](BENCHMARKS.md). Each selected 4.5-bit model improved perplexity, teacher agreement and next-token accuracy over both 4.5-bit controls. This snapshot precedes the remaining lower-rate controls, paired interval tables, task scoring and deployment measurements. The CPU verification services wait for the corresponding complete campaign reports.

## All required common-prefix rows and matched controls

[All three projection budgets](BENCHMARKS.md) now have a matched reference for each of the twelve independently selected fits. In addition to the 24 mandatory rows, five further labels identify the corresponding treatments at lower rates. The 1.7B lower-rate control at each checkpoint also won its NVFP4 development comparison. The 3-bit and 2.5-bit choices save space and lose token accuracy relative to those controls. Further checks include the NLL alternatives, secondary panels, intervals and generated tasks. Model card assembly now checks score provenance against the pinned loader revision before including task results.

## Completed common-prefix campaign

All 82 planned rows verified in [the campaign ledger](results/campaign/quality.json), including six aliases of identical files. The [locked score table](BENCHMARKS.md) now includes the five additional Instruct alternatives selected for NLL. Two Instruct calibration procedures can differ substantially on turn endings even if their overall token scores are close. At 135M the 3-bit winner predicted 746 of 1,008 end markers. Original NVFP4 predicted 384. Their accuracy difference on assistant content was only −0.12 percentage points. Generated stopping behavior requires separate checks.

The CPU service produced eight interval reports. It verified 41 pooled rows, 412 breakdown rows and 2,458 matched comparisons in the three quality CSVs. A second reader using the archived CPU environment reproduced all estimates from the public item rows. The [prediction changes](results/prediction-changes.csv) distinguish recovered teacher errors from changes that leave both models wrong. See REPRODUCE.md. The task campaign now runs the BF16 references, starting with 1.7B Instruct job 58fa71c25f and 1.7B Base job 4b99b9d79d. Monitor via `python3 -m scripts.campaign_status`. The two-card timing and public release checks remain pending.

## First full task reference

The 1.7B Base BF16 suite completed in 3,725 seconds with no prompt truncations. The [task results](TASKS.md) and corresponding item statistics cover 49,711 questions. The nine-group mean is 49.02%. The five-shot GSM8K measure is 30.86% with 68 invalid answers and 76 replies reaching the length limit. These counts can overlap. Run `python3 -m scripts.suite_page --verify --partial` for this snapshot. No generated text, raw answer keys or original prompts are included. Both Instruct BF16 suites are running. The controller checks hashes and continues automatically.

## Both small BF16 references

The complete [135M task reference results](TASKS.md) now cover 49,711 Base items and 35,831 Instruct items. The Base suite took 1,553 seconds and the chat suite took 3,221 seconds. The Instruct checks include 541 IFEval prompts, 834 instructions and 27 BBH subtasks. Zero-shot IFEval passed 22.55% of prompts under strict scoring and 24.21% under loose scoring. Of 541 generations, 229 reached the output cap. Prompt truncation and generation limits have separate counters. The two large Instruct workers now evaluate BF16 and original NVFP4.

## Checkpointed restart and deployment checks

Both 1.7B Instruct workers resumed from the existing frozen campaign. See [the restart record](results/campaign/core-resume-01.json) for the 358 saved batches and elapsed time before the stop. Each completed batch passed the digest check. The original and matched controls, selected recipes, campaign fingerprint and test prompts are unchanged.

The deployment preflight found 100 distinct runtime and weight combinations plus 34 dense decodes used for comparison. Each Base subset has 42,990 targets. The two Instruct subsets cover 8,314 and 9,939 assistant targets in size order. Both sizes use the same selected task IDs within variant. CPU cache and drift checks passed on 135M development data. Final packed GPU results are pending.

## All four BF16 task references

Instruct at 1.7B scored 48.82% over the seven task groups. Its [35,831 items](TASKS.md) include all 27 BBH subtasks, the full IFEval set and 1,319 five-shot GSM8K questions. No question lost input tokens. Of 250 word-sorting generations, 132 reached the output cap. The seven-group mean weights this subtask as one of the 27 equally weighted BBH scores. The suite occupied 16,340 seconds across both attempts, including 12,241 before the stop. See the [earlier attempt](results/campaign/core-resume-01.json).

The [worker-time ledger](results/campaign/quality-cost.csv) covers all 82 token campaign labels, 76 measured jobs and six file-identical aliases. The measured jobs totaled 3.47 worker-hours including startup and cooling. Run `python3 -m scripts.campaign_costs quality --verify` to check the files and costs. Original NVFP4 is running on both large checkpoints.

## Original NVFP4 across all four checkpoints

The [eight completed task suites](TASKS.md) now give direct BF16 and original NVFP4 comparisons for each checkpoint. The original control lost 1.27 and 2.23 percentage points on Base at 135M and 1.7B, and 1.25 and 1.57 points on Instruct. These are differences between unrounded scores. At 1.7B, Instruct GSM8K fell by 5.99 points while the four-component IFEval mean rose 0.63 points. The all-method analysis will pair the same items across the full locked panel before drawing conclusions. Run `python3 -m scripts.suite_page --verify --partial` for this snapshot. Both large treatment-matched controls are running.

## First 1.7B finalists on the full task lists

The 4.5-bit Base fit scored 48.57% on the nine task groups. Its gains against original and matched A NVFP4 were 1.77 and 1.58 percentage points. The 4.5-bit Instruct fit scored 48.55% across seven groups, with gains of 1.29 and 1.18 points. BF16 scored 49.02% and 48.82% respectively. Each fit used all 49,711 Base or 35,831 Instruct prompts without truncating the inputs. See [the task breakdown and token metrics](TASKS.md).

On five-shot 1.7B Instruct GSM8K, original NVFP4 and matched A each solved 558 of 1,319 questions. They shared 408 successes, with another 150 unique to each control. That difference in which answers were correct matters for paired comparisons. Both 135M 4.5-bit suites are now running. Extra controls, the lower rates, final intervals and deployment measurements remain outstanding.

## Four completed 4.5-bit comparisons

At 135M, 4.5-bit Base reached 31.84% and Instruct reached 30.53% on the [core task lists](TASKS.md). The measured gains against original NVFP4 were 1.05 and 0.87 points respectively. Against the 4.5-bit matched controls they were 0.35 and 0.95 points. Compare these with the corresponding BF16 means of 32.05% and 30.90%. On 135M Base, matched NVFP4 scored higher on TriviaQA even though its average was lower. Both 1.7B 3-bit tests are now running.
