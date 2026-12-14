# Airfoil RL · Retrieval-guided FiLM-PPO

Rank candidate airfoils against lift, area and thickness constraints, then refine a selected shape with a conditional PPO policy. The policy adjusts 14 CST coefficients. The V5.1 experiments use a fixed operating point of 4° angle of attack, Reynolds number 1,000,000 and Mach 0.

**[中文说明](docs/zh.md)** · [Experiment setup](docs/experiments.md) · [License](LICENSE)

## Try retrieval locally

From the repository root with Python 3.10–3.12, run

```bash
python -m pip install "numpy>=1.24,<3"
python -m scripts.demo_retrieval --task cruise --target-cl 0.8
```

The demo fits 30 CST shapes, assigns synthetic aerodynamic coefficients and prints up to five eligible designs. Try `--target-cl 1.5` to see an empty feasible set. It uses a temporary directory and runs offline. The synthetic scores illustrate the ranking logic only.

## How the optimizer works

1. Express the target lift, permitted error, area interval, thickness bounds and objective weights as numerical requirements. A natural-language adapter is optional.
2. Rank candidates by feasibility, normalized constraint violation and design score. Check a retrieved start online before refinement.
3. Condition the FiLM policy on the requirement. Search within the local coefficient bounds and retain the initial design as a candidate.
4. Compare with random actions and COBYLA on the same starts. Track design attempts separately from actual solver calls.

| Task | Entry point |
| --- | --- |
| Define and validate requirements | [Requirement compiler](src/requirements/v5.py) |
| Rank starting shapes | [Retrieval](src/optimization/task_aware_retrieval.py) |
| Train the policy | [Training](train_rl.py) · [Environment](src/optimization/multi_objective_env.py) |
| Evaluate held-out conditions | [Generalization](scripts/evaluate_v5_1_generalization.py) |
| Compare methods | [Matched baselines](scripts/evaluate_v5_1_baselines.py) · [Call budgets](scripts/analyze_v5_1_call_efficiency.py) |

## Run the tests

Use an isolated Python environment. The full suite exercises the real environment with synthetic inputs, test doubles for XFOIL and scripted language-model replies.

```bash
python -m venv .venv
# Activate the environment using the command for your shell.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
```

Formal training requires XFOIL and a compatible local protocol and candidate library. The repository excludes research data, generated results, checkpoints, manuscript materials and credentials. The [experiment guide](docs/experiments.md) explains the input layout, checks and output directories.

## Contributing

Run `python tools/check_public_tree.py` after staging changes. To run this check automatically on each local commit, use `git config --local core.hooksPath hooks`. The check inspects staged paths, file sizes and common credential patterns. Review the diff before pushing.

The original MIT notice is preserved in [LICENSE](LICENSE).
