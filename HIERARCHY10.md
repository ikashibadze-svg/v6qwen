# SOC bounds before token access

Run python hierarchy10.py in the Qwen CPU environment described in QWEN1000.md. No dataset is needed. The benchmark used the ten original final-position vectors from Qwen2.5-0.5B and its tied embedding weights. Timings cover the output head only. Two PyTorch CPU threads, randomized order, five rounds after warmup. Setup including both indexes took 12.85 s.

For each group store center c, covering radius R and coordinate extrema. Split query x into its 16 largest absolute components p and remaining vector r. For every row w in the group, w·x is at most both c·x + R‖x‖ and c·r + R‖r‖ + max_box(w·p). Take the tighter bound with numerical slack. One stored representative per root gives an incumbent lower bound. Evaluate the two metadata tables in batches. Discard a leaf if it or its parent cannot reach that floor. These checks do not require a query-time scan of vocabulary weights. Preprocessing does. Outside timings, the test checks every bound against actual maxima. Ambiguous final rankings fall back to a full projection.

[Measurements](results/hierarchy10.csv). All four modes returned the same token on all ten prompts in every round.

| Mode | Mean ms | Median ms |
|---|---:|---:|
| FP32 | 27.651 | 24.769 |
| Two-level bounds and candidate gathering | 363.054 | 290.666 |
| Same with compressed screen only if every leaf survives | 338.022 | 287.989 |
| Compressed screen alone | 27.157 | 22.805 |

All 256 root bounds survived every query. On average 9389 of 9614 leaves survived. Half the queries needed a full retry after candidate gathering. The token_rows field counts distinct vocabulary rows covered, including retries, not total reads. Mean coverage 150224 of 151936. The hybrid screen branch never triggered, so timing differences between tree modes are noise. The prototype pays for metadata gathers, an almost full FP32 indexed copy and sometimes another projection. It misses the 10x target. This small test does not establish a universal performance limit.
