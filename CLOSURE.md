# Demand-driven resolution of a GPT-2 token

Run python closure.py, python spectral.py and python cache_control.py separately in the environment described in README.md. The first two tests use full precision output weights. The cache control is a separate experiment.

## Hidden uncertainty

For a single next-token query, compute the first 11 blocks and the last attention output. Only the requested position needs a final MLP. Compute all 3,072 activations a, but defer terms of the output projection. The current partial residual h includes the bias. Each unseen row P_i can contribute a_i P_i. Let C remove the coordinate mean. A conservative radius on the missing centered residual is

    R = sum_i |a_i| ||C P_i||₂

The second test also bounds R by the spectral norm of the matrix of unit centered rows times the Euclidean norm of the vector of individual impacts. It changes the initial allocation too, so it is not an isolated comparison of the two bounds. Row norms and the spectral bound are prepared once. Timings exclude this setup and include the full single-token decision from input IDs.

LayerNorm normalizes the augmented vector (C h, sqrt(D epsilon)). For radius R smaller than its length L, the largest possible angle is arcsin(R/L). Consequently the unit direction changes by at most twice the sine of half this angle. Use 2 if R >= L. The bound on each logit is this chord times sqrt(D) times the norm of its output row multiplied coordinatewise by the LayerNorm gain. The implementation adds a numerical margin of 0.002. This is a real-arithmetic argument with empirical FP32 checks, not a verified floating-point certificate.

SOC intersects old and new intervals and drops tokens whose upper bound falls below the best lower bound. V6 acquires another batch of high-impact terms while the projected answer is ambiguous. Planning uses an estimated budget. Stopping requires a singleton. Inconclusive cases run the native final projection. The audit checks every retained interval against the independently computed native logits before timings. Audit traces list cumulative acquired terms and candidates before each test. The number of terms omitted counts only the final MLP output of one position. Sorting, activation evaluation, index selection, retries and projections are additional costs.

## Measured results

- [Triangle audit](results/closure_audit.csv), [paired times](results/closure_times.csv). All 100 tokens matched. 86 were resolved before exhausting the MLP. Mean 3026.98 terms of 3072 and 107550.11 vocabulary rows scored, including retries. Three timing rounds. Full 80.10 ms, closure 103.50 ms on average.
- [Spectral audit](results/spectral_audit.csv), [paired times](results/spectral_times.csv). All 100 tokens matched. 74 closed early, including 44 on the first pass. Mean 3033.03 terms and 63326.02 vocabulary rows scored. Two timing rounds.

Spectral full 80.40 ms, closure 86.29 ms on average. Example at index 1: 3019 acquired terms left 5 candidate tokens out of 50257. Adding 36 terms resolved one token, leaving 17 terms unevaluated.

## Separate cache control

[Per-query results](results/cache_control.csv). The previous state comes from the preceding text position of the same causal model. The 1024 candidates are selected exclusively from previous-position logits. This is a control on GPT-2, not a reproduction of another model. Set MODEL to a local compatible causal LM directory to test a different bias-free output head. Measurements cover head work only, two randomized rounds on 100 prompts.

| Method | Mean ms | Top-1 matches |
|---|---:|---:|
| Full current logits | 15.186 | 100 |
| Previous logits available, select then score current rows | 1.218 | 86 |
| Previous logits available, select then update differences | 1.438 | 86 |
| Compute previous logits, select and score current rows | 16.166 | 86 |
| Subset available, direct | 0.781 | 86 |
| Subset and previous logits available, delta | 0.907 | 86 |

All 768 coordinates changed with a strict nonzero criterion. Candidate recall limits top-1 accuracy. Without a bound on omitted rows, this cache is experimental and does not guarantee preservation of the leading token.
