# Notes for agents

`llmlab` benchmarks, evaluates and fine-tunes small models on one workstation, served through LM Studio. `README.md` explains the commands, `docs/remote-gpu.md` how to run them on another machine's graphics card.

- Before a pull request: `python -m ruff check src tests` and `python -m pytest -q`. The tests marked `integration` need LM Studio, model weights or a training environment and are left out by default; say so when a change was not tried with them.
- The core has no dependencies. What training needs stays in the extra `train`; torch is installed by `scripts/setup.ps1`, because its index depends on the accelerator.
- Training and long evaluations run on the machine with the graphics card, through `scripts/remote.ps1` with `-Detach`, not on the laptop.
- Settings of one machine go into `configs/lab.local.toml`, which git ignores. Weights, runs and downloaded tools stay in `workspace/` and `tools/`, also ignored.
- This repository is public: evaluation and training data are public or invented, never real customer or company material.
- A number in the documentation comes from a run, with the machine and the model it was measured on. Whether a model may be released is decided by `configs/release-policy.toml`; do not loosen it to let one pass.
