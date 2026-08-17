# Design Decisions

Format: decision — date — what I chose — why — what I gave up.
"Undecided" is a valid entry. Update when a decision changes; don't delete
the old one, strike it through and note why it changed.

## Scope
- **Model**: GPT-2 124M (smallest). Chosen because weights are small
  enough to iterate on and the architecture is the canonical decoder-only one.
- **Inference only, no training.** Weights come pretty-printed from HuggingFace.

## Hardware / backend
- **CPU target**: Apple M2 Pro, ARM64.
- **GPU target**: UNDECIDED — CUDA (needs cloud/university GPU, more
  transferable) vs Metal (local, instant iteration). Decide by: <date>.

## Numerics
- **Precision**: fp32 throughout for v1. Chosen for debuggability —
  fp16/bf16 makes reference-diffing much harder. Revisit after correctness.
- **Diff tolerance vs Python reference**: max abs error < 1e-4. 
  (Record actual observed error per layer here as I go.)

## Memory layout
- **Tensor layout**: UNDECIDED — row-major vs column-major.
- **Weight storage**: raw fp32 .bin dumped from HF, own header format.
  Chosen over safetensors to avoid a parser dependency in v1.
- **Note**: HF GPT-2 uses Conv1D, so stored weights are transposed
  relative to nn.Linear. Confirmed on: <date>.

## Implementation order
Reference dump → LayerNorm → matmul → MLP → single-head attn →
multi-head + causal mask → 12 blocks → lm_head → sampling → tokenizer.

## Optimizations (with measured numbers)
| Change | tok/s before | tok/s after | Notes |
|---|---|---|---|
| baseline naive | | | |
| KV cache | | | |
| tiled matmul | | | |
| multithreading | | | |

## Open questions
-