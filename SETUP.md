# Setup and execution (Ubuntu, RTX 5060 `sm_120`)

Run these steps from the repository root.

## 1. Python 3.12, PyTorch, and smoke test

1. Install `uv` and create a Python 3.12 virtual environment:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   uv venv --python 3.12 --seed .venv
   source .venv/bin/activate
   ```

2. Install PyTorch (`>=2.7.0`) with CUDA 12.8 (`cu128`) for Blackwell `sm_120`, then install project dependencies:

   ```bash
   pip install --upgrade pip
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```

   If a future PyTorch release no longer publishes `cu128` wheels, use `--index-url https://download.pytorch.org/whl/cu130`. `cu130` also supports `sm_120` on NVIDIA driver 595+.

3. Check `sm_120` kernel execution and run the offline unit tests:

   ```bash
   export CUBLAS_WORKSPACE_CONFIG=:4096:8
   python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_arch_list()); assert any('120' in a for a in torch.cuda.get_arch_list()), 'Missing sm_120'; x=torch.randn(64,64,device='cuda'); print('CUDA matmul OK:', (x@x).sum().item())"
   pytest tests/test_pipeline.py
   ```

4. Download the three 224×224 MedMNIST+ datasets, then run the 6-script smoke test (`config.smoke.yaml`):

   ```bash
   python src/data.py
   RUN_LOG=results/smoke_e2e/run_all.log bash run_all.sh config.smoke.yaml
   ```

   Expect `pytest` to pass, `data.py` to print `breastmnist` label `'0': 'malignant'` and `pneumoniamnist` label `'1': 'pneumonia'`, and `results/smoke_e2e/handoff/verification_report.txt` to end with `PIPELINE PLUMBING & SCHEMA CHECK: PASS`. `results/checkpoints/` stays empty during the smoke test.

5. Commit any environment-compatible edits before the full run so `all_metrics.json` records the exact commit SHA.

## 2. Full resumable experiment

`bash run_all.sh` activates `.venv/bin/python`, switches to the project directory, and writes logs to `results/run_all.log`:

```bash
bash run_all.sh
```

Completed runs store a `config_hash` and `completed=True` flag written atomically (`os.replace`). A run is skipped on resume only when both the checkpoint and `.npz` hashes match.

If a MedMNIST download or `DataLoader` worker error occurs, fix `num_workers` or retry the download, then re-run `bash run_all.sh`. If CUDA runs out of memory, lower `eval_batch_size` (and/or `num_workers`) first. If training itself runs out of memory, use `grad_accum_steps` with `--overwrite` from a clean start so the effective batch size remains 32 across all runs.

Leave `batch_size`, `lr`, `weight_decay`, `epochs`, `patience`, split ratios, random seeds (`42, 123, 2026`), unweighted `CrossEntropyLoss`, `disable_hflip_datasets`, and `clinical_positive_class` mappings (`pneumoniamnist: 1`, `breastmnist: 0`) unchanged. Do not change metrics or schema checks in `verify_completion.py` to force a pass.

## 3. Check outputs

Confirm `results/handoff/verification_report.txt` ends with:

```text
PIPELINE PLUMBING & SCHEMA CHECK: PASS
```

Review any non-fatal scientific warnings printed above that line. Inspect the four PNGs in `results/figures/` for layout, labels, and overlapping text, including row 4 of `fig4_triage_case_grid.png`. The writing inputs are `results/handoff/CHAPTER_HANDOFF_REPORT.md`, `results/handoff/all_metrics.json`, and `results/figures/*.png`.
