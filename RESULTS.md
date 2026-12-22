# GPT-2 top-1 experiments

The reference is the greedy token from GPT-2, not a factual answer. Each row counts distinct prompts. Times cover one prompt per call, including the output decision. Each series randomizes the order of both prompts and methods. Ratios divide the total time of the paired baseline by that of each method. Brackets give 95% paired bootstrap intervals over prompts.

Environment: Linux x86-64, PyTorch 2.7.1+cpu, Transformers 4.48.3, SDPA, one CPU thread, AVX-512 kernel. GPT-2 model.safetensors SHA-256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. Extra persistent SOC storage was 77,395,780 bytes. Loading, tokenization and index build time excluded.

## Initial screen and layer-9 witness

[Raw measurements](results/measurements.csv) · 100 prompts × 3 repetitions. Index build 1.61 s.

| Method | Agreement | Early exits | Full FP32 retries | Mean ms | Median ms | Speed ratio |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Full | 100/100 | 0 | — | 77.66 | 72.32 | 1 |
| SOC | 100/100 | 0 | 46 | 76.50 | 73.87 | 1.015 [0.976, 1.057] |
| SOC + early | 97/100 | 5 | 45 | 85.17 | 81.66 | 0.912 [0.874, 0.952] |

The screen retained 1.97 rows on average, at most eight. Five prompts exited early and only two of those matched. On prompt 84, “London is the capital of the United”, layer 9 chose “ States” while layer 12 chose “ Kingdom”. The other early errors were prompts 62 and 99.

## Hidden directions only

[Raw measurements](results/geometry.csv) · 90 prompts × 3 repetitions. Distance threshold 0.246107, calibrated only on the ten original prompts. No vocabulary access for the exit decision.

| Method | Agreement | Early exits | Mean ms | Median ms | Speed ratio |
| --- | ---: | ---: | ---: | ---: | --- |
| Full | 90/90 | 0 | 85.80 | 77.11 | 1 |
| SOC | 90/90 | 0 | 82.41 | 76.63 | 1.041 [0.989, 1.096] |
| Geometry | 59/90 | 40 | 74.43 | 70.18 | 1.153 [1.090, 1.221] |

Only 9 of 40 early exits agreed. The layer 8–9 displacement does not bound the effect of the remaining layers.

## Refined output screen

[Raw measurements](results/refined.csv) · 100 prompts × 4 repetitions. Index build 1.68 s. The refinement was developed after observing the initial retry rate and evaluated again on the same inputs. No transformer blocks were skipped.

| Method | Agreement | Full FP32 retries | Mean ms | Median ms | Speed ratio |
| --- | ---: | ---: | ---: | ---: | --- |
| Full | 100/100 | — | 78.17 | 74.67 | 1 |
| Refined SOC | 100/100 | 1 | 71.57 | 69.37 | 1.092 [1.074, 1.114] |

The mean time reduction was 8.45%. At these timings, about 255 requests amortize the extra index preparation. The improvement comes from compressed vocabulary access with selective refinement. The experiment did not establish that hidden-state early exit can preserve every reference token.

CSV fields: i is the zero-based index in prompts(), rep is the randomized round, mode is the policy, ms is the time, depth counts executed blocks, id and ref are token IDs, size is the final shortlist length (zero when unused), fallback records a repeated full projection.
