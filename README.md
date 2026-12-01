# RDNA Lab

A hardware-native language model training and research engine for AMD GPUs, starting with the Radeon AI PRO R9700.

**Status: design proposal. No training engine or performance results are implemented or claimed yet.**

## Motivation

Can a specialized, single-GPU training runtime compete with general-purpose frameworks while giving researchers direct control over how neural networks learn? RDNA Lab explores the stack from GPU matrix instructions to model training dynamics, without requiring PyTorch or ROCm in the core runtime. PyTorch/ROCm remains an independent correctness and performance reference.

## Goals

- Pretrain language models from random initialization on a single 32 GB GPU.
- Implement forward and backward kernels, explicit memory management, mixed precision and optimizer updates in C++ and Vulkan.
- Study pure attention, Gated DeltaNet (GDN) and hybrid models under controlled conditions.
- Expose activations, gradients, recurrent states, attention caches and intermediate checkpoints for causal interventions.
- Measure throughput, peak VRAM, energy per token, numerical accuracy and validation loss against optimized baselines.

## Proposed architecture

```text
Experiment configuration / CLI
         |
Model graph + training loop + intervention API
         |
Explicit forward/backward graph + AdamW
         |
Tensor buffers / allocator / dispatch scheduler
         |
Vulkan compute kernels (SPIR-V)
         |
AMD RDNA 4 GPU (R9700)
```

The core runtime targets Vulkan compute. Cooperative matrix support and available BF16/FP16 capabilities must be queried at runtime; unsupported features require a validated fallback. FP32 accumulation and optimizer state are the initial correctness target.

## Initial model experiment

| Setting | Proposed value |
|---|---|
| Parameter budget | 100M, then scale after validation |
| Architecture | 20 layers: 16 GDN + 4 attention, subject to parameter budgeting |
| Hidden width | 640 (adjust to match budget) |
| Vocabulary | 16,384 |
| Context | 1,024–2,048 tokens |
| Data | 1B training tokens as an initial full-run target |
| Initialization | Random |
| Optimizer | AdamW |
| Precision | BF16 or FP16 inputs, FP32 accumulation and optimizer state |

Start with a tiny attention-only model to validate the complete training loop before introducing recurrent backward kernels. The proposed hybrid dimensions do not guarantee an exact 100M parameter count. No external dataset is bundled; choose a documented, appropriately licensed corpus, record its provenance and keep evaluation data separate.

## Kernel priorities

1. Tensor storage, transfers, dispatch and timestamp profiling.
2. GEMM forward and backward, including transpose variants and matrix-core acceleration.
3. Embedding, RMSNorm, residual addition, SwiGLU and cross-entropy.
4. Causal attention forward and backward, initially reference implementations followed by tiled/fused variants.
5. AdamW, gradient accumulation, clipping and checkpoint/resume.
6. GDN recurrence, gating and backward propagation, followed by chunked implementations.

## Research questions

- When do retrieval-specialized layers and heads emerge during training?
- How do recurrent memory and attention divide the work of storing and retrieving exact information?
- Can attention history be selectively shortened without harming retrieval or general language quality?
- Can targeted gradient or precision policies reduce computation without degrading learning?

The initial motivation includes a reported hybrid-model buried-PIN ablation: erasing recurrent state after prefill did not break retrieval, while disabling long-range attention did; one attention layer was particularly important. These observations are preliminary, not independently verified here, and do not establish GDN independence during prefill or generalize to other tasks.

See [research protocol](docs/research.md) and [engineering design](docs/engineering.md).

## Performance philosophy

Faster is meaningful only at comparable numerical correctness and learning quality. Compare identical model configurations, data order, effective batches, optimizer settings and precision against PyTorch eager and optimized/compiled baselines where supported. Do not claim speedups until measured.

## References

- [llm.c](https://github.com/karpathy/llm.c)
- [Vulkan cooperative matrices](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html)
- [AMD ROCm documentation](https://rocm.docs.amd.com/)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [Retrieval Head Mechanistically Explains Long-Context Factuality](https://arxiv.org/abs/2404.15574)

## License

Not selected yet. Public visibility alone does not grant an open-source license.
