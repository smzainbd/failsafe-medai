# Antigravity Execution Runbook (Lenovo Legion 5i — Ubuntu 26.04 LTS, RTX 5060 `sm_120`)

Follow these 3 sequential chunks inside `~/research/failsafe-medai` (plugged in, dGPU Mode).

---

## Chunk B1 — Python 3.12 + Blackwell (`cu128`/`cu130`) Setup & End-to-End Smoke Test (~10–25 min, incl. ~3 GB MedMNIST+ downloads)

1. Install `uv` (Ubuntu 26.04 ships Python 3.14 only, and PEP 668 blocks system `pip3`) and create a seeded **Python 3.12** virtual environment:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   uv venv --python 3.12 --seed .venv
   source .venv/bin/activate
   ```

2. Install PyTorch (`>=2.7.0`) with **CUDA 12.8 (`cu128`)** for Blackwell `sm_120`, then install project dependencies:
   ```bash
   pip install --upgrade pip
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```
   *(If a future PyTorch release no longer publishes `cu128` wheels, use `--index-url https://download.pytorch.org/whl/cu130`; `cu130` also supports `sm_120` on NVIDIA driver 595+.)*

3. Verify Blackwell `sm_120` kernel execution and run offline unit tests:
   ```bash
   export CUBLAS_WORKSPACE_CONFIG=:4096:8
   python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_arch_list()); assert any('120' in a for a in torch.cuda.get_arch_list()), 'Missing sm_120'; x=torch.randn(64,64,device='cuda'); print('CUDA matmul OK:', (x@x).sum().item())"
   pytest tests/test_pipeline.py
   ```

4. Download & verify all three 224×224 MedMNIST+ datasets (~2.6 GB raw pixels for BloodMNIST alone from Zenodo), then run the full 6-script isolated end-to-end smoke test (`config.smoke.yaml`):
   ```bash
   python src/data.py
   RUN_LOG=results/smoke_e2e/run_all.log bash run_all.sh config.smoke.yaml
   ```
   **Gate:**
   - `pytest` passes 100%;
   - `data.py` prints `breastmnist` labels containing `'0': 'malignant'` and `pneumoniamnist` labels containing `'1': 'pneumonia'`;
   - `results/smoke_e2e/handoff/verification_report.txt` ends with `PIPELINE PLUMBING & SCHEMA CHECK: PASS` while `results/checkpoints/` remains empty.

5. Ensure a clean git commit before launching the full experiment so `all_metrics.json` records the exact commit SHA:
   ```bash
   git status
   ```
   *(If you made environment-compatible edits, commit them cleanly before Chunk B2.)*

---

## Chunk B2 — Full Resumable Experiment Run (~1.5–3.0 hrs)

Run the full 27-run pipeline (`bash run_all.sh` automatically activates `.venv/bin/python`, switches to the project directory, and tees logs to `results/run_all.log`):
```bash
bash run_all.sh
```

**Troubleshooting Rules for Antigravity:**
- Completed runs store a `config_hash` and `completed=True` flag written atomically (`os.replace`); resume skips a run only when both checkpoint and `.npz` hashes match.
- If a transient HuggingFace/MedMNIST download error or `DataLoader` worker issue occurs, fix **only** `num_workers` or retry the download and re-run `bash run_all.sh`.
- If CUDA OOM occurs, lower `eval_batch_size` (and/or `num_workers`) first. If training itself OOMs, use `grad_accum_steps` with `--overwrite` from a clean start so effective batch size remains 32 across **all** runs.
- **Do NOT** change `batch_size`, `lr`, `weight_decay`, `epochs`, `patience`, split ratios, random seeds (`42, 123, 2026`), unweighted `CrossEntropyLoss`, `disable_hflip_datasets`, or `clinical_positive_class` mappings (`pneumoniamnist: 1`, `breastmnist: 0`).
- **Do NOT** force `verify_completion.py` to pass by altering metrics or relaxing schema checks.

---

## Chunk B3 — Plumbing Check & Writing Handoff (~2 min)

1. Confirm `results/handoff/verification_report.txt` ends with:
   ```text
   PIPELINE PLUMBING & SCHEMA CHECK: PASS
   ```
   and review any non-fatal scientific `WARNINGS:` printed above it.
2. Visually inspect the 4 PNGs in `results/figures/` for clean layout, readable labels, and zero overlapping text (including Row 4 silent failures in `fig4_triage_case_grid.png`).
3. Upload `results/handoff/CHAPTER_HANDOFF_REPORT.md`, `results/handoff/all_metrics.json` (if needed), and `results/figures/*.png` to Gemini to draft your World Scientific chapter.
