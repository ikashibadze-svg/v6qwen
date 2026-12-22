# Triangle-based active set on Qwen2.5-0.5B

Run python triangle10.py with the environment from COMBINED10.md. The measured run used the same ten normalized final vectors and tied FP32 output weights. No previous logits. Five randomized paired rounds, two CPU threads. The clock includes centroid scoring, sorting, boundary detection, and packed token scoring, excluding preprocessing. The new 2048 × 2048 FP32 distance table occupies 16 MiB and took 64.8 ms to build.

Scale each centroid by its cluster's maximum weight norm. Sort by dot product with x. For adjacent scaled centers a and b, use the projected difference x·(a−b)/‖a−b‖. This is the score gap divided by the base of the triangle (x,a,b). The script checks the squared-distance identity and base lengths independently before timing. For positive gaps starting above or at the sample mean score, accumulate the deviations of projected gaps from their mean and cut at the maximum. Equal scores stay together. This rule has no tuned margin or predetermined active count. The index size and decision rule are design choices. It is not a proof that excluded tokens cannot win.

[All timings](results/triangle10.csv). All four modes agreed on all ten inputs in every round.

| Mode | Mean cones | Mean rows | Mean ms | Median ms | Ratio of means |
|---|---:|---:|---:|---:|---:|
| Full | 2048 | 151936 | 28.718 | 27.496 | 1 |
| Fixed control | 38 | 2174.7 | 1.320 | 1.153 | 21.76 |
| Cumulative without distances | 103.4 | 5669.7 | 2.772 | 2.821 | 10.36 |
| Triangle | 105.6 | 5801.8 | 3.513 | 3.295 | 8.17 |

Distances changed the boundary for only two prompts (zero-based 1 and 7), expanding both sets. No speed benefit or improvement in agreement was observed. This small development set cannot establish generalization.
