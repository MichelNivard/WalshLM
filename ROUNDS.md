# Adaptive experiments

## Round 1. Recover local precision

The crossed 135M runs use nearest transformed coefficients for a candidate selector. Reducing the residual error by changing the selector alone can miss solutions that need slightly different coefficients under correlated activations. Estimate the optimal local change from the current gradient and the regularized block Gram. Quantize that target with legal codes, then update the cross-block gradient after each accepted change. Compare the nearest, inverse-diagonal, full-block and joint directions at a fixed shortlist length. Include a time-matched smaller list and a second reverse sweep. For NVFP4 apply the same procedure with its legal E4M3FN scales and E2M1 values.

At 2.5 bits also test the two D4 layouts in PROTOCOL.md against the scalar starting point. Screen early, middle and late Q and down matrices from each checkpoint. Measure projected error on held-out development activations. Include the same fixed list, exhaustive references where tractable, allocation alternatives and several shared and structured bases. Report approximation regret separately. Promote using the preregistered rule. A candidate scoring well on unweighted MSE can still fail on generation.

### Hypothesis about residual length

At layer 15 the first small Base raw 1× run lost substantial residual length in w2, much less in pair and very little in w4. Normalization improved w2 development quality at both calibration sizes. Direction alone can mask a radial error that changes the relative size of a later branch. Compare normalized loss against normalized loss with an additional penalty on log RMS ratio. Use separate means for the first four positions and the other positions, a smooth L1 penalty at 0.1 and a coefficient of 0.1 after normalizing the angular term by target energy. Record these strata separately and check the next two blocks. Compare with the raw and mixed controls. In particular test whether later agreement rises without an increase in assistant NLL. No new payload.

### Hypothesis about prompt processing

On the first small chat development probe, the two generation families other than rewriting showed a floor even for BF16. Assistant-only weights can omit prompt positions that carry context into the first reply. Estimate causal importance on calibration by teacher attention from each response start to its preceding context. Add the normalized received attention to prompt weights and hold total prompt mass equal to the hybrid treatment. Contrast hybrid, assistant, start and end emphasis, uniform, and a shuffled equal-mass attention control. Look for a reduction of first-token NLL and improved generated constraints or memory. Preserve and report the observed floor, including when effects cannot be resolved. Do not select on any locked prompts.

Future rounds will be specified after observing the preceding screens and development results. No result in this file is a final-set measurement.
