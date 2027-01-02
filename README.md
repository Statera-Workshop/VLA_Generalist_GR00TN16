# VLA_Generalist_GR00TN16

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `control.action_policy` |
| Learning paradigm (method) | multi-stage (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | 5 Fourier GR1 demonstration episodes of the authors' repository, open loop |
| Verdict | **pass** - stable, below the reference |
| Metric | normalised action error, 16 steps (lower is better) = **0.5251** (reference: chance / trivial baseline = 0.8567) |
| Compute | 0.0 GPU-h on one RTX 4090, seed 777 |


## Notes

GR00T N1.6 3B (NVIDIA 2025); weights nvidia/GR00T-N1.6-3B; 2048 steps of 5 episodes, the 12 moving joints of 26; mean action 0.8567, repeating the last recorded command 0.1741 (better than the model; the model does not get this command); median correlation over the joints 0.83; scored again from the stored predictions, the first score counted resting joints: 1.3191 (reference 0.1464), fail; seed 777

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
