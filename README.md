# Recurrent Intelligence: From First Principles

An open, implementation-first learning project for understanding and building recurrent language models from first principles.

The project develops a small decoder-only language model, establishes a transparent Transformer baseline, and then progressively introduces recurrence and Dory-inspired design ideas. The goal is not to claim a faithful reproduction of NVIDIA Dory2 where public architectural details are unavailable. Instead, every reproduced mechanism, approximation, and original experiment will be clearly identified.

## Learning philosophy

- Build model components explicitly; do not load pretrained weights or delegate the core model to a ready-made implementation.
- Use PyTorch as the tensor, automatic differentiation, and accelerator runtime.
- Use **uv** for Python version management, dependency resolution, virtual environments, and reproducible project setup.
- Explain the mathematics before implementing each component.
- Pair notebook explanations with executable code, tests, gradient checks, and small experiments.
- Keep educational notebooks readable and reusable implementation code modular.
- Record data provenance, configuration, seeds, hardware, software versions, and evaluation methodology.

## Hardware targets

The primary training target is a single NVIDIA RTX 5090 (32 GB VRAM, 64 GB system RAM). A MacBook Pro M4 Max with 36 GB unified memory is a secondary environment for notebook development, portability, and supported-device testing. Device-specific behavior must be detected at runtime rather than assumed.

## Planned curriculum

1. Foundations: environment, tensors, matrix operations, computational graphs, autograd, and numerical precision.
2. Language modelling: text processing, tokenization, embeddings, next-token prediction, loss, training, and generation.
3. Transformer baseline: causal self-attention, positional information, normalization, feed-forward blocks, residual paths, and a decoder-only model.
4. Training systems: initialization, AdamW, schedules, accumulation, clipping, mixed precision, checkpointing, and profiling.
5. Recurrence: recurrent state updates, weight sharing, recurrent depth, gradient flow, and stability.
6. Dory-inspired model: explicit input/core/output stages, shared recurrent computation, and variable-depth inference.
7. Experiments: controlled comparisons, loop-count ablations, compute/quality trade-offs, and evaluation.

## Repository layout

- `notebooks/`: sequential, explanation-rich learning notebooks.
- `src/recurrent_intelligence/`: reusable implementation modules.
- `tests/`: correctness and numerical tests.
- `configs/`: versioned experiment configurations.
- `experiments/`: run metadata and results.
- `docs/`: architecture decisions, conventions, glossary, and references.

## Getting started

Install **uv** first. Follow the official installation instructions for your operating system: https://docs.astral.sh/uv/getting-started/installation/

From the repository root, install the project's pinned Python version (3.12), resolve dependencies, and create the environment:

```bash
uv python install 3.12
uv sync
```

The project uses `pyproject.toml` as its dependency and tool configuration. The repository includes a committed `uv.lock`. When dependencies or platform-specific sources change, regenerate it with `uv lock` and commit the updated lockfile.

Register the project environment as a Jupyter kernel and launch JupyterLab:

```bash
uv run python -m ipykernel install --user --name recurrent-intelligence --display-name "Python (Recurrent Intelligence)"
uv run jupyter lab
```

Run Python tools and tests through the managed environment:

```bash
uv run python --version
uv run pytest
```

For the RTX 5090 on Windows or Linux, `pyproject.toml` selects the official PyTorch CUDA 12.8 wheel index. On macOS, PyTorch is resolved from the default package index and can use the MPS backend when available. If your driver/platform requires a different PyTorch build, follow the official selector at https://pytorch.org/get-started/locally/ and update the `torch` source configuration in `pyproject.toml`, then regenerate `uv.lock` with `uv lock`.

Start with `notebooks/phase-00-foundations/`.

## Scope and scientific integrity

This is an educational research implementation, not a claim of parity with any proprietary or incompletely documented system. Results must include model configuration, dataset and license, training tokens/steps, optimizer settings, hardware, software versions, random seeds, and evaluation protocol. Performance claims must be measured and reproducible.

## Contributions

See [CONTRIBUTING.md](CONTRIBUTING.md) for notebook structure, coding standards, tests, and contribution expectations.
