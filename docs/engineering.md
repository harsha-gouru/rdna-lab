# Engineering design

## Proposed layout

```
include/rdna/       # Tensor, device, model and training interfaces
src/runtime/        # Vulkan instance, device, queues, descriptors, synchronization
src/tensor/         # Buffer views, strides, dtype, allocation and reuse
src/model/          # Embeddings, transformer blocks, GDN and hybrid configuration
src/train/          # Explicit backward, gradient accumulation, optimizer, checkpoints
src/inspect/        # Hooks, ablations, activation and gradient capture
shaders/            # GLSL/SPIR-V compute kernels
tests/              # CPU/reference parity and numerical tests
benchmarks/         # Operator and end-to-end measurements
experiments/        # Reproducible research configurations and results
```

These are planned modules, not implemented files.

## Runtime design

Use persistent device-local allocations and typed tensor views. Make shape, strides and dtype explicit. Reuse buffers only after their last forward/backward consumer and GPU synchronization requirements are satisfied. Record command buffers with appropriate compute-to-compute memory dependencies. Avoid unnecessary host-device transfers. Use GPU timestamps for kernel measurements and wall-clock time for full steps.

Prefer a small explicit backward graph to a general autograd system. Each operator declares saved tensors, gradient outputs and temporary workspace. Keep a CPU reference for every mathematical operator, including GDN state updates. Validate matrix layout, transposes, masks, strides, odd shapes and padding.

## Numerical validation

- Compare FP32 forward outputs against a reference with declared tolerances.
- Verify backward kernels with finite differences on tiny FP64 CPU examples and compare gradients against an independent autograd reference.
- Verify mixed-precision error distributions, overflow behavior and loss scaling where needed.
- Match a full optimizer step and short deterministic training trajectory.
- Overfit a tiny fixed batch and demonstrate checkpoint/resume parity.

## Memory budget

For conventional mixed-precision AdamW, a rough budget is 16 bytes per parameter (low-precision weights and gradients, FP32 master weights, two FP32 moments). Actual layout varies. A 100M model therefore uses roughly 1.6 GB before activations and workspace. Measure peak memory, account for recurrent states and attention intermediates, and use activation recomputation or microbatching if needed.

## Performance experiments

Measure GEMM shapes representative of actual training; compare scalar, tiled and cooperative-matrix paths. Record GPU/driver versions, shader compiler, dispatch geometry, precision, warmup and timing methodology. For end-to-end runs report tokens/sec, peak allocated VRAM, validation loss versus tokens and energy per token if reliable power measurements are available.
