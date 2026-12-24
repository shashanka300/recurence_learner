# Development Conventions

## Python implementation

Use readable, small functions with explicit inputs and outputs. Add type hints to reusable modules. Keep side effects at application or training boundaries. Prefer deterministic behaviour where practical and make randomness controllable through explicit seeds.

For tensor-heavy code, document shapes using the project notation. Example: an activation tensor may be described as `x: [B, T, C]`. State expected dtype and device where relevant.

## Numerical correctness

- Check shapes and important input invariants.
- Check outputs for finite values in numerical tests.
- Test edge cases such as empty or minimal sequences where applicable.
- Use tolerances appropriate to dtype; do not expect bitwise identity across devices.
- Include gradient checks or analytical reference comparisons for foundational operations when practical.
- Synchronize accelerator work before timing it.

## Notebook structure

Each notebook should follow this order:

1. Problem and motivation
2. Learning outcomes and prerequisites
3. Intuition and visual explanation
4. Mathematical formulation and derivation
5. Incremental implementation
6. Tests, reference checks, and gradient checks
7. Experiments and performance analysis
8. Exercises
9. Limitations and references
10. Acceptance criteria and next step

Keep explanatory prose close to the code it motivates. Avoid large unexplained code dumps. A notebook should run top-to-bottom in a clean environment.

## Reproducibility

Set and record random seeds. Record package versions and device information. Save experiment configuration alongside results. Never commit credentials, private datasets, large checkpoints, or unlicensed material.

## Performance claims

Separate correctness tests from performance benchmarks. Warm up the device, synchronize before and after timed accelerator regions, repeat measurements, and report the measurement method. Include batch size, sequence length, dtype, model dimensions, hardware, and software versions.

## Git workflow

Use focused branches and commits. Keep generated notebook outputs cleared unless an output is essential to understanding a result. Review diffs for accidental data, secrets, and unrelated changes before opening a pull request.
