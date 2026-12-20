
This is the full build guide. Do the phases in order, because each one ends with a decision point.

### Phase 0: Setup (days 1-2)

Repo layout

tiered-kv/

  sim/        # trace loader, cache simulator, policies

  kernels/    # Triton kernels + PyTorch reference

  integration/# HF cache class

  bench/      # benchmark + plotting scripts

  results/    # CSVs and figures (commit these)

  docs/       # writeup

  tests/

Kaggle checks (do these before anything else)

1. Turn on a T4 x2 GPU session and run nvidia-smi. Note that T4 supports fp16 but not bf16.
2. Confirm import triton works and run the Triton vector-add tutorial.
3. Load Qwen2.5-1.5B in fp16 with HF and generate 50 tokens.
4. Save your work to a GitHub repo, because Kaggle sessions don't persist.

Do the arithmetic by hand. KV bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_value. For Qwen2.5-3B I recall 36 layers, 2 KV heads and head_dim 128, which gives about 36.9 KB per token in fp16. Verify these in the model's config.json. A 4096-token context is then about 151 MB, and reading it once at the T4's roughly 320 GB/s takes about 0.47 ms. That number is the baseline for your whole kernel phase.

### Phase 1: The simulator (weeks 1-3, CPU only)

#### Step 1: Get a trace

* The Mooncake traces on GitHub are JSONL with timestamp, input_length, output_length and hash_ids. The hash IDs represent 512-token blocks, so a shared prefix is a shared run of IDs.
* Look for the Alibaba or Qwen traces released with the "KVCache Cache in the Wild" paper, and check their repo for the format.
* If a trace is hard to get, generate a synthetic one (a Zipf distribution over system prompts plus multi-turn sessions). Label it clearly as synthetic.

#### Step 2: Build the baseline cache

* A request is a list of block IDs. Its hit length is the number of leading blocks found in the cache, because a block is only reusable if every block before it is also present.
* On a request, look up the prefix, touch the hit blocks (LRU update), insert the new blocks, and evict from the LRU tail until you're under capacity.
* Record, per request: tokens hit, tokens total, and time.
* Sanity check: with infinite capacity, your hit rate should match the published "ideal hit rate" for that trace (the Alibaba paper reports about 62% and 54% for its two traces). If it doesn't, your block-matching logic is wrong. Fix it before moving on.

#### Step 3: Add the stack-distance check

Compute the LRU hit rate for all capacities from one pass over the trace (Mattson's algorithm). Your direct simulation at several sizes should agree with it exactly. This gives you a correctness test and a free hit-rate-vs-capacity curve.

#### Step 4: Add the tiers

* Each block has a tier: FP16 (cost 1.0), INT8 (about 0.5 plus scale overhead), INT4 (about 0.25 plus scale overhead). Use cost per block in bytes, not block counts.
* Pressure-driven demotion (try this first): when memory is full, instead of evicting the LRU block, demote it one tier. Evict only blocks that are already at the lowest tier.
* Idle-time demotion (second policy): a background rule demotes a block after it's been idle for T seconds, and evicts only under pressure.
* A "hit" at a lower tier still counts as a hit, but record which tier served it, so you can later attach a quality cost.

#### Step 5: Baselines that matter

Compare at equal memory against:

1. LRU with all blocks in FP16.
2. LRU with all blocks in INT8.
3. LRU with all blocks in INT4.

Baselines 2 and 3 are the important ones. Uniform quantization also stretches capacity, so tiering has to beat it, otherwise the idea adds nothing.

#### Step 6: Sweep and plot

Sweep capacity (log scale), tier thresholds, and the trace. Plot token hit rate vs. memory, and the fraction of hit tokens served from each tier.

#### Gate 1 (end of week 3)

Does tiering beat uniform INT8 at the same memory on at least one realistic trace? If yes, continue. If no, the honest finding is "uniform quantization is enough," and you pivot to the kernel-only project (Phase 2 plus the Halftone-style roofline analysis), which is still a solid resume item.

### Phase 2: The kernel (weeks 3-5)

#### Step 1: Reference implementation (PyTorch)

Write ref_decode_attention(q, k_q, v_q, scales, lengths) that dequantizes to fp16 and calls scaled dot-product attention. All your tests compare against this.

#### Step 2: Choose the quantization format first

Keep it simple: group-wise asymmetric quantization along head_dim, group size 32 or 64, with an fp16 scale and zero-point per group, for both K and V. A later refinement is per-channel K and per-token V, as in the KIVI paper, but don't start there.

INT4 packing: two values per byte along head_dim, so byte = lo | (hi << 4).

#### Step 3: INT8 decode kernel

Design (flash-decoding style):

* Grid: (batch, kv_head, kv_split).
* Each program loads the query group for its KV head. For Qwen2.5-3B that's 8 query heads per KV head under GQA.
* Loop over KV blocks of BLOCK_N tokens: load int8 K, load scales, dequantize in registers, compute q·kᵀ, update the running max and sum (online softmax), load int8 V, dequantize, accumulate.
* Write a partial output plus log-sum-exp per split. A second small kernel combines the splits.
* Use tl.dot if it works on the T4. If you hit Turing limitations, fall back to elementwise multiply and tl.sum. Decode is bandwidth-bound, so this usually costs little.

#### Step 4: Test the kernel properly

* Random shapes: sequence lengths that aren't multiples of the block size (1, 17, 513, 4095), batch sizes 1-16, and head counts matching your models.
* Assert max absolute error against the reference stays small.
* Test with realistic data (real K/V captured from the model), not only random noise, because real keys have outlier channels.

#### Step 5: INT4 kernel

Same structure with an unpack step: low nibble x & 0xF, high nibble x >> 4, then subtract the zero-point. Re-run all tests.

#### Step 6: Benchmark

* Warm up, call torch.cuda.synchronize() before and after timing, run at least 100 iterations, and report the median and the spread.
* Sweep sequence length (1k, 2k, 4k, 8k, 16k) and batch size (1, 4, 8, 16).
* Compute the roofline: bytes read ÷ bandwidth. Plot your kernel's achieved bandwidth as a percentage of the peak.
* Compare against the reference path. Optionally compare against FlashAttention or SDPA on fp16 KV as the fair "no quantization" baseline.
* If you land below the ceiling, investigate why (occupancy, uncoalesced loads, register pressure) and write that analysis down. It's valuable.

#### Gate 2 (end of week 5)

Is the INT8 kernel faster than the dequantize-then-SDPA path? If not, profile with Nsight or Triton's tools before going on. Don't add INT4 to a slow INT8 kernel.

### Phase 3: Integration and quality (weeks 5-6)

1. Cache class: subclass HF's DynamicCache. Store K and V as packed tensors plus scales. On each decode step, quantize the new token's K/V, append it, and call your kernel for attention. Keep the most recent N tokens in fp16 if quality needs it (a "residual window"); report whether it helps.
2. Quality: run perplexity on WikiText-2 for fp16, INT8 and INT4 KV, using two model sizes. Then run one long-context task (a needle-in-a-haystack test, or a LongBench subset) with the prefix quantized, since prefixes are what tiering touches.
3. Tier effect on quality: take the tier mix from your simulator (for example "30% of hit tokens come from INT4") and measure quality at that mix. This connects Phase 1 to Phase 3.
4. Speed: measure tokens per second and time-to-first-token end to end.

#### Gate 3

If INT4 degrades quality noticeably, report that and make INT8 the main result, with INT4 as an ablation.

### Phase 4: Write-up and release (weeks 7-8)

* README: one-paragraph summary, one command to reproduce each figure, hardware used, and a limitations section.
* Writeup (3-6 pages): problem, related work (cite the papers from the search), method, results with all baselines, honest limitations.
* Release: public GitHub repo, committed result CSVs and plots, and optionally a short blog post.
* Resume bullets: use only measured numbers, taken straight from your result files.

### Time and quota tips for Kaggle

* Do all trace and simulator work on CPU, and save GPU hours for the kernel and quality phases.
* Develop kernels on small shapes first, and run full sweeps in a single session.
* Commit result files after every run so a session timeout doesn't lose anything.

### If you fall behind

Priority order, from most to least essential: simulator with honest baselines, then the INT8 kernel with a roofline analysis, then HF integration with perplexity, then INT4, then the long-context evaluation. Each stopping point is still a shippable project.

**
