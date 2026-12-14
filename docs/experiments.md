# V5.1 experiment setup

The demo and default tests work without the study files. The formal evaluation is tied to one frozen protocol. It verifies the protocol, candidate library and source fingerprints before it loads models. A changed training file or different dataset requires a separately versioned experiment.

## Local inputs

Keep these paths outside version control. All commands below run from the repository root.

```text
results_v5/protocol_v5_1/
    task_aware_protocol_v5_1.json
    v5_1_freeze_manifest.json
    v5_1_training_library_416.csv
results_v5/training_v5_1/retrieval-local-film-ppo__seed{0,1,2}/
    training_summary.json
    training_history.json
models_v5/training_v5_1/retrieval-local-film-ppo__seed{0,1,2}/
    ppo_airfoil_conditional_film.zip
```

The training library supplies candidate identifiers, 14 CST parameters, validity flags, geometry, lift and drag. The protocol specifies 240 training conditions, 72 evaluation conditions and a local coefficient margin of 0.08. The formal checks reject synthetic inputs. To try a custom study, use the Python ranking interface in [the demo](../scripts/demo_retrieval.py) or inspect `python train_rl.py --help` for standalone training options.

## Check, train and evaluate

Use the pinned Python dependencies from [requirements.txt](../requirements.txt). Select the PyTorch wheel appropriate for your machine. The original training stack used PyTorch 2.6.0 with CUDA 11.8. Install XFOIL separately and supply its path. The PowerShell examples use a local executable.

```powershell
.\scripts\run_v5_1_training.ps1 -Mode check
.\scripts\run_v5_1_training.ps1 -Mode train -Seeds 0,1,2 -Xfoil .\xfoil.exe
.\scripts\run_v5_1_generalization.ps1 -Mode check -Offline
.\scripts\run_v5_1_generalization.ps1 -Mode all -Xfoil .\xfoil.exe
.\scripts\run_v5_1_baselines.ps1 -Mode all -Xfoil .\xfoil.exe
```

An offline check verifies local inputs and builds the retrieval plan. It does not run a solver or certify inference readiness. The full evaluators perform a small trial before formal evaluation and check input identity on resume. Use `-Mode resume` after an interrupted evaluation. Use a fresh output directory for a new experiment.

The baseline runner uses the bounds centered on each retrieved start and caches the float32 designs actually evaluated. It writes to `results_v5/baselines_v5_1_corrected`. The separate repair utility is for migrating an archived v1 run only. Existing experiments retain their original code fingerprints.

## Optional features

- Set `AIRFOIL_TEST_PROTOCOL` to the full path of the original protocol to exercise the integration tests against local frozen inputs. The library and freeze manifest must be alongside it.
- For language-based requests, install `python -m pip install "openai>=1,<3"` and supply `DEEPSEEK_API_KEY` through the environment or a local copy of [the example](../.env.example) named `.env`. Check configuration with `python scripts/compile_requirement_v5_deepseek.py --check-config`. Sending a request can incur provider charges.
- For an offline analysis of completed runs, use `python scripts/analyze_v5_1_call_efficiency.py --help`. The analysis validates per-start bindings and counts failed solver evaluations. It reports budget after initialization separately from setup cost.
