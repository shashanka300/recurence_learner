# Architecture

## Purpose

Build an educational recurrent language model from first principles. The project progresses from tensor and optimization fundamentals to a small decoder-only baseline, then to a recurrent, shared-weight language-model core inspired by publicly described recurrent architectures such as Dory2.

This repository is a learning and experimentation resource. It does not claim exact Dory2 parity. Any feature whose public specification is incomplete must be labelled as an approximation or an original experiment.

## Design principles

1. **Explicit implementation:** implement token embeddings, attention, normalization, feed-forward blocks, recurrence, loss, and training loops in project code.
2. **PyTorch as substrate:** use PyTorch for tensor operations, autograd, and accelerator kernels. Do not reinvent CUDA or production autograd.
3. **Inspectable computation:** make tensor dimensions, recurrent state transitions, and gradient paths visible.
4. **Incremental correctness:** validate each component before composing larger modules.
5. **Reproducibility:** record seeds, data provenance, configuration, software versions, hardware, and evaluation results.
6. **Baseline first:** establish a conventional decoder-only Transformer baseline before attributing effects to recurrence.

## Conceptual model

The intended recurrent language-model decomposition is:

- **Input block:** maps token representations into the recurrent hidden representation.
- **Shared recurrent core:** applies a shared transformation repeatedly for K steps. The exact state-update design is an explicit research decision and must be documented.
- **Output block:** maps the final recurrent representation to vocabulary logits.
- **Training and inference controller:** defines recurrence depth, loss computation, optimization, and optional variable-depth inference experiments.

The first implementation should use a fixed recurrence count. Adaptive or input-dependent depth is a later experiment, not an assumed property of the initial model.

## Repository layers

- `notebooks/`: narrative lessons, derivations, experiments, and exercises.
- `src/recurrent_intelligence/`: reusable, tested implementation modules.
- `tests/`: unit, numerical, shape, and gradient tests.
- `docs/`: architecture decisions, conventions, glossary, and references.
- `configs/`: versioned experiment configurations when introduced.

## Learning milestones

1. Foundations: environment, tensors, matrix operations, computational graphs, autograd, backpropagation, and precision.
2. Language modelling: text processing, tokenization, embeddings, next-token prediction, cross-entropy, training, and generation.
3. Transformer baseline: positional information, Q/K/V, causal attention, multi-head attention, normalization, feed-forward layers, residuals, and decoder-only composition.
4. Training engine: initialization, AdamW, schedules, accumulation, clipping, mixed precision, checkpointing, and profiling.
5. Recurrence: recurrent state, weight sharing, gradient flow through repeated transformations, loop conditioning, variable depth, and stability.
6. Recurrent model: input block, shared recurrent core, output block, and controlled-depth inference.
7. Research: baseline comparisons, loop-count sweeps, compute/quality trade-offs, adaptive recurrence, and ablations.

## Model scale strategy

Start with a small correctness model in the approximate 10M–30M parameter range. Move toward 100M only after data, training, and evaluation pipelines are reliable. Consider 300M only when measured throughput, memory, and validation behaviour justify it.

The primary training target is a single NVIDIA RTX 5090 with 32 GB VRAM and 64 GB system RAM. A MacBook Pro M4 Max with 36 GB unified memory is a secondary development and portability target. Hardware-specific optimizations must not compromise a clear CPU reference path.

## Tensor notation

Use the following conventions consistently:

- B: batch size
- T: sequence length
- C: model hidden width
- H: attention head count
- D_head: per-head dimension
- K: recurrent iteration count
- V: vocabulary size

Document any local deviation at the point of use.

## Experiment record

Every meaningful training run should capture code revision, configuration, seed, dataset and license, preprocessing, model dimensions and parameter count, optimizer, learning-rate schedule, batch and sequence lengths, precision, hardware/software versions, tokens processed, validation metrics, throughput, and peak memory.
