# Active sets from score spacings

Run python gap10.py with the same CPU environment and flat index as COMBINED10.md. The measured run reused the ten final normalized Qwen2.5-0.5B input vectors, with no prior logits. Setup and transformer time are excluded. Five randomized paired repetitions on two CPU threads. Ranking, boundary selection, packed weight access and top-1 are included.

Sort center scores times maximum row norm in descending order. Keep positive adjacent drops whose upper endpoint is at least the current sample mean. This avoids picking a cliff at the bottom. Ties stay together. If no drop qualifies, use all cones. Both rules are heuristics with no fitted cutoff. The largest rule splits at the biggest eligible drop. The cumulative rule splits at the maximum running sum of drops minus their sample mean. Only fixed38 uses a predetermined size, as a control.

[Measurements](results/gap10.csv). Each row below counts distinct prompts. Ratios divide paired total times, not medians.

| Rule | Mean cones | Mean rows | Match | Mean ms | Median ms | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Full | 2048 | 151936 | 10/10 | 39.922 | 29.902 | 1 |
| Fixed 38 | 38 | 2174.7 | 10/10 | 2.329 | 1.180 | 17.14 |
| Largest | 2.3 | 148.3 | 5/10 | 2.917 | 0.978 | 13.69 |
| Cumulative | 103.4 | 5669.7 | 10/10 | 4.079 | 2.834 | 9.79 |

The cumulative rule selected 78–135 cones. Neither rule reached 24x at full agreement. The results are noisy and in-sample. No bound is established on omitted tokens.
