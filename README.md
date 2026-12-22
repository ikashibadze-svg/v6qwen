# SOC + V6 on GPT-2

CPU experiment for greedy next-token selection. Compare each variant with the same 12-block forward pass and one FP32 vocabulary projection at the last position. The reference token is also checked against Hugging Face GPT2LMHeadModel.forward. The original uploaded script is unchanged.

## Reproduce

Use Linux x86-64, GCC and Python 3.12. Run from the repository root. Allow access to Hugging Face for the first model download or provide the local gpt2 directory from openai-community/gpt2, including model.safetensors and tokenizer files.

~~~bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.48.3 tokenizers==0.21.4 huggingface-hub==0.34.4 safetensors
python soc_v6.py
python geometry.py
python refined.py
python report.py
~~~

Run the scripts sequentially. Each writes a separate JSON file. The report produces CSVs and a paired bootstrap by prompt with 3,000 resamples. The scripts use one PyTorch thread and time pretokenized inputs independently, including the actual checks, projection, fallbacks and token selection. Index preparation and model loading are separate. The AVX-512 path compiles a small local C kernel with GCC. The portable fallback expands half precision weights for every query and should not be used to reproduce the speed measurements.

## Algorithms

- **soc_v6.py** uses binary16 copies of the output rows with FP32 accumulation. For a normalized hidden state x and original row w, the bound on the difference from using a rounded row v is ‖x‖₂ ‖w−v‖₂ by Cauchy–Schwarz. Add a conservative margin for both FP32 reductions. Keep all rows whose upper bound reaches the maximum lower bound. This still scans 50,257 compressed rows. It reduces memory traffic and the number of original rows needed. It does not produce all logits or probabilities.
- **refined.py** tightens the intervals of the survivors with FP64 products and a per-row absolute product sum. If the best lower bound fails to exceed every other upper bound, run the original FP32 projection. The numerical assumptions are finite normal-range inputs, FP32 multiply and accumulation with round-to-nearest, no TF32, and the supplied GPT-2 weights. This is an engineering check, not a machine-verified proof. A test with zero hidden state forces the tie fallback. All 12 blocks always run in this mode.
- **early** in soc_v6.py examines the directions after blocks 8 and 9. When cosine exceeds 0.90, it scores the compressed vocabulary once and checks the motion of the leader relative to seven rivals in the original geometry. The gap must remain positive at the prior layer, be at least 4 now and exceed twice its latest absolute change. Otherwise continue to block 12. These conditions cannot bound the remaining transformer updates.
- **geometry.py** checks only the distance between the unit directions of the layer-normalized final-position states from blocks 8 and 9. Set the threshold to the second smallest distance on the ten original prompts. Evaluate the other 90 separately. Commit to depth 9 or 12 before looking at any vocabulary weights. The output selector runs at the chosen depth only. This is an empirical early exit, not a guarantee.

## Scope

The 90 additional prompts are fixed examples written for this experiment. No external correctness labels are used. The tests measure top-1 agreement, not truth, perplexity, sampling or sustained generation with a KV cache. Each timing comparison uses its own contemporaneous full baseline. Relative speed is the ratio of total baseline time to total variant time. The interval captures variation across prompts in this run, not between machines. See [results](RESULTS.md).
