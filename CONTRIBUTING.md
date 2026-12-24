# Contributing

Thank you for contributing to **Recurrent Intelligence: From First Principles**.

## Project principles

- Implement model components explicitly; do not use pretrained weights or ready-made model implementations for the core learning path.
- Use PyTorch for tensors, automatic differentiation, and accelerator execution. The project is not an attempt to recreate CUDA or production-grade autograd.
- Explain the reasoning behind each implementation, including mathematical assumptions, tensor shapes, numerical considerations, and trade-offs.
- Keep experiments reproducible and distinguish verified facts from hypotheses.
- Treat this as a Dory-inspired educational implementation, not an exact reproduction of Dory2 unless the relevant architecture and training details are publicly specified and reproduced.

## Development environment

Use `uv` as the single source of truth for the Python version and dependencies. The repository pins Python 3.12 in `.python-version`. Add or remove dependencies with `uv add` and `uv remove`; do not maintain a separate requirements file. Keep `pyproject.toml` and `uv.lock` in sync. Run project commands through `uv run` and install the environment with `uv sync`.

## Contribution workflow

1. Open an issue describing the proposed change, question, or experiment.
2. Keep changes focused and incremental.
3. Add tests for reusable code and validation cells for notebook implementations.
4. Record dataset provenance, licenses, configuration, seeds, and relevant hardware/software details.
5. Update documentation when interfaces, assumptions, or architecture decisions change.
6. Avoid committing model weights, datasets, credentials, checkpoints, or generated artifacts.

## Notebook expectations

Each instructional notebook should include motivation, learning outcomes, prerequisites, intuition, mathematical derivation, incremental implementation, tests or reference checks, experiments, exercises, limitations, and a clear acceptance criterion.

## Code quality

Prefer small, typed, well-named functions. Make tensor shapes explicit in comments or docstrings where they are not obvious. Check input invariants and fail with actionable error messages. Keep reusable implementations under `src/`; notebooks should teach and exercise those implementations rather than become an unstructured application codebase.

## Pull requests

Describe the problem, the approach, validation performed, expected limitations, and any follow-up work. Do not claim performance improvements without reproducible measurements.
