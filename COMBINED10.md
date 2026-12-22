# Flat SOC 2048 with two stopping rules

Run python combined10.py in the Linux x86-64 AVX-512 CPU environment of QWEN1000.md. The measured run reused only the ten final normalized Qwen2.5-0.5B hidden vectors from the original prompts and the tied FP32 output weights. No previous logits. Two PyTorch threads, randomized paired method and prompt order, five rounds after warmup. Setup using the cached flat index took 12.55 s, excluding the original offline clustering.

[Raw paired measurements](results/combined10.csv). All modes matched all ten next-token IDs on all repetitions.

| Method | Mean ms | Median ms | Ratio of mean times |
|---|---:|---:|---:|
| Full FP32 | 52.191 | 40.472 | 1 |
| Fixed 38 control | 3.754 | 2.450 | 13.90 |
| Empirical | 5.131 | 3.508 | 10.17 |
| Bounded | 49.030 | 43.226 | 1.06 |

Empirical uses centroid dot product times max row norm. The active set contains scores at or above the query mean plus two sample standard deviations, with a one-cone minimum. The multiplier is fixed, but there is no fixed logit margin or probe count. An AVX-512 dot-product kernel reads only active packed blocks. This skips unselected cones heuristically, with no global guarantee. Mean 57.1 cones, 3243.8 rows.

Bounded reuses Witness.decide with the 2048 flat labels. It reads every compressed row for numerical intervals, visits cones by decreasing upper bound and refines only contenders. Mean 2.7 cones, 4.2 refined rows, zero retries. See WITNESS10.md for numerical assumptions. The fast empirical result cannot be attributed to the bounded algorithm.

The earlier 24x result was on a separate run. This small sample has substantial timing noise and was used for development. Neither dynamic mode reached 24x in this comparison. No whole-model speed claim.
