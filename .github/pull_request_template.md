## What changed in DiffusionServe?

Describe the failure or limitation and the smallest example that exposes it.

## Evidence

Which fixed prompt, seed and denoising schedule were used? Compare token output before claiming a speedup. Identify the warm and cold cache runs.

For changes in the relevant path, start with `python -m pytest -q tests/test_cache.py`. Record the commands actually run, any skips and the remaining untested configurations.
