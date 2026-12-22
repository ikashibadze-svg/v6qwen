# Local V6 propagation

Run python frontier10.py from the repository root with the NETWORK10.md environment. The measured run used the same ten final Qwen2.5-0.5B hidden vectors and tied weights. No previous logits. Five randomized paired rounds on two CPU threads. [Raw data](results/frontier10.csv)

A vertex-to-triangle incidence list takes 1.24 ms to build after graph construction. Each query starts from the same seed rule as propagate.c. Each newly active vertex enters a queue once. Every incident triangle receives a counter increment. Only the second activation can enable the remaining corner. Eligibility is fixed within the query, so a failed eligibility test needs no retry. Processing queue generations preserves synchronous rounds. Queue exhaustion means no allowed activation remains. This relies on monotone activation. It does not support deactivation within one query.

The audit compared exact active ID sets and round counts before scoring. Both versions use Dynamic Budget: the closure size selects that many highest-ranked cones. The selected cones can differ from the graph vertices. The audit matched on all ten prompts. Full FP32, scan and queue tokens agreed on all 50 paired measurements.

| Mode | Mean ms | Median ms |
|---|---:|---:|
| FP32 | 26.089 | 25.755 |
| Full triangle scan | 1.5155 | 1.2176 |
| Local queue | 1.4808 | 1.2404 |

Ratio of total times 17.62x vs FP32. Mean reduction versus scan 2.29%, with no median improvement. The 24x target was missed. Separate closure-only timing including seed selection and binding overhead, 100 repeats on the same ten score vectors, averaged 107.16 vs 64.43 microseconds. Average scan checks 7542.6 vs 83.6 incident updates and 14.6 second-activation checks. These operations have different costs. Setup, transformer and audit time are excluded. No claim of exact prediction on unseen prompts.
