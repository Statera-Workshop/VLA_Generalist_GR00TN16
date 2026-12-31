# VLA_Generalist_GR00TN16 (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `control.action_policy` |
| Learning paradigm (method) | multi-stage (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **fail** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this model did not converge, or did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - not below the reference
- normalised action error, 16 steps (lower is better): **1.3191** (reference: 0.1464)
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it converge

Have you trained this model successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings (learning rate, schedule, batch size, number of steps) or code changes that made it converge,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | 5 Fourier GR1 demonstration episodes of the authors' repository, open loop |
| Verdict | **fail** - not below the reference |
| Metric | normalised action error, 16 steps (lower is better) = **1.3191** (reference: chance / trivial baseline = 0.1464) |
| Compute | 0.004 GPU-h on one RTX 4090, seed 777 |


## Notes

GR00T N1.6 3B (NVIDIA 2025); weights nvidia/GR00T-N1.6-3B; 2048 steps of 5 episodes, 19 moving joints of 26; mean action 0.8264, holding the last command 0.1464; median correlation over the joints 0.76; peak VRAM 6.3 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/gr4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/gr4.py --model groot_n16_r2
python - <<'EOF'
import json; print(json.load(open("runs/vla4_groot_n16_r2/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
