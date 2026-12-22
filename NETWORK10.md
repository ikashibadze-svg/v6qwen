# Shared triangle closure

Run python network10.py with the environment described in COMBINED10.md. The paired CPU run used the ten saved final normalized Qwen vectors and tied FP32 weights. Index preparation and transformer computation excluded. Five randomized repetitions per prompt, two CPU threads. [Raw timings](results/network10.csv)

Each of 2048 normalized centers forms a triangle with its two nearest neighbors in 896 dimensions. Deduplication gives 1934 triangles and 942 vertices shared by multiple triangles. Graph setup took 102 ms. Initial active centers are obtained by repeated above-mean splits on centroid score times maximum row norm until the squared seed count fits the vertex count, or splits stall. This size rule and the propagation rule are heuristic choices, even though there is no fitted threshold or fixed active count.

Any two active corners activate the third if its score reaches the global mean. Updates propagate synchronously until no vertex changes. C implementation checked against PyTorch and a synthetic three-round chain. Rank closure also includes all higher-scored vertices after each step. Budget uses the final network count to select the highest scores once. These two alternatives were designed after observing a failure on prompt 2, so this is exploratory in-sample evaluation.

| Method | Mean cones | Mean ms | Matches |
|---|---:|---:|---:|
| Full | 2048 | 31.368 | 10 |
| Fixed 38 | 38 | 1.466 | 10 |
| Seed | 28.9 | 1.059 | 9 |
| Network | 37.6 | 1.374 | 9 |
| Rank | 894 | 18.226 | 10 |
| Budget | 37.6 | 1.503 | 10 |

The budget policy gives 20.87x by total time. No method reached 24x with all tokens matching on this measure. These constraints describe selection policy, not guaranteed bounds on unseen logits.
