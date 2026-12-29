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
