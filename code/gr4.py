"""gr4.py - NVIDIA Isaac GR00T N1, N1.5 and N1.6, the authors' weights and code on the authors' demonstration episodes, first-pass check (S-infer).

    python p4/gr4.py --model n15      # n1 n15 n16
Data: the 5 recorded Fourier GR1 pick-and-place episodes shipped with the authors' repository (Apache 2.0). From every 16th frame the model gets the camera image,
the joint state and the instruction and predicts 16 steps; all steps are compared with the recorded actions of both arms and hands (open loop).
Metric: mean absolute error, every joint divided by its standard deviation over the episodes, lower is better. Only joints that move (deviation above 0.05) count.
Reference: the mean action, as in the other VLA tests (--rule mean), or the better of the mean action and repeating the last recorded command (--rule hold).
Changed after the first scoring (2027-01-02): the first version counted joints with a deviation above 0.001, so the resting left arm (0.004 - 0.024 rad) decided the
result, and used --rule hold. The notes give both references and the first score. --rescore scores the stored predictions again without running the model.
The episodes are examples of the training robot: this checks loading, preprocessing and action decoding, not generalisation or task success.
"""
import argparse
import sys

import numpy as np
import torch

from p4common import ROOT, clean_hf, finish, gpu_note, guarded, make_run

MODELS = {"n1": ("nvidia/GR00T-N1-2B", "gr00t_n1", "GR00T N1 2B (NVIDIA 2025)"),
          "n15": ("nvidia/GR00T-N1.5-3B", "gr00t_n15", "GR00T N1.5 3B (NVIDIA 2025)"),
          "n16": ("nvidia/GR00T-N1.6-3B", "gr00t_n16", "GR00T N1.6 3B (NVIDIA 2025)")}
KEYS = ("left_arm", "right_arm", "left_hand", "right_hand")
HZ = 16


def recorded(folder):
    """actions [T D] of every episode, both arms and hands"""
    import json

    import pandas as pd
    m = json.loads((folder / "meta/modality.json").read_text())["action"]
    ix = np.concatenate([np.arange(m[k]["start"], m[k]["end"]) for k in KEYS])
    return [np.stack(list(pd.read_parquet(f)["action"])).astype(np.float32)[:, ix] for f in sorted(folder.glob("data/chunk-000/*.parquet"))]


def old(mid, code, ver):
    """N1 / N1.5: returns predict(episode, step) -> [16 D], recorded actions per episode"""
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy
    c = DATA_CONFIG_MAP["gr1_arms_only" if ver == "n1" else "fourier_gr1_arms_only"]
    cfg = c.modality_config()
    pol = Gr00tPolicy(model_path=mid, embodiment_tag="gr1", modality_config=cfg, modality_transform=c.transform(), denoising_steps=4)
    ds = LeRobotSingleDataset(dataset_path=str(code / "demo_data/robot_sim.PickNPlace"), modality_configs=cfg, video_backend="decord", video_backend_kwargs=None,
                              transforms=None, embodiment_tag="gr1")

    def predict(e, t):
        o = {k: v for k, v in ds.get_step_data(e, t).items() if not k.startswith("action.")}
        a = pol.get_action(o)
        return np.concatenate([np.asarray(a[f"action.{k}"], np.float32).reshape(HZ, -1) for k in KEYS], 1)
    return predict, recorded(code / "demo_data/robot_sim.PickNPlace")


def new(mid, code):
    """N1.6"""
    from copy import deepcopy

    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.eval.open_loop_eval import parse_observation_gr00t
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from huggingface_hub import snapshot_download
    pol = Gr00tPolicy(EmbodimentTag.GR1, snapshot_download(mid), device="cuda")
    mc = pol.get_modality_config()
    ld = LeRobotEpisodeLoader(dataset_path=str(code / "demo_data/gr1.PickNPlace"), modality_configs=mc, video_backend="decord", video_backend_kwargs=None)
    ob = deepcopy(ld.modality_configs)
    ob.pop("action")
    T = [ld[i] for i in range(len(ld))]

    def predict(e, t):
        d = extract_step_data(T[e], t, ob, EmbodimentTag.GR1)
        o = {**{f"state.{k}": v for k, v in d.states.items()}, **{f"video.{k}": np.array(v) for k, v in d.images.items()}}
        for k in ld.modality_configs["language"].modality_keys:
            o[k] = d.text
        a, _ = pol.get_action(parse_observation_gr00t(o, ld.modality_configs))
        return np.concatenate([np.asarray(a[k][0], np.float32).reshape(-1, a[k].shape[-1])[:HZ] for k in KEYS], 1)
    return predict, recorded(code / "demo_data/gr1.PickNPlace")


def score(run, note, mid, A, P, same, rule, first=""):
    """P [N D'] predictions of the joints with deviation above 1e-3, in the order of the replay"""
    al = np.concatenate(A)
    mu, sd = al.mean(0), al.std(0)
    n = len(P) // HZ
    fr = [(x, t) for x in A for t in range(0, len(x) - HZ, HZ)][:n]
    R = np.concatenate([x[t:t + HZ] for x, t in fr])
    hold = np.concatenate([np.repeat(x[max(t - 1, 0)][None], HZ, 0) for x, t in fr])
    full = np.repeat(mu[None], len(P), 0)
    full[:, sd > 1e-3] = P
    use = sd > 0.05
    v, m, h = (float((np.abs(q - R) / np.where(use, sd, 1))[:, use].mean()) for q in (full, mu[None], hold))
    cor = [np.corrcoef(full[:, i], R[:, i])[0, 1] for i in np.where(use)[0]]
    ref = m if rule == "mean" else min(m, h)
    ok = same and v < ref
    return finish(run, "pass" if ok else "fail", "stable, below the reference" if ok else ("repeated output differs" if not same else "not below the reference"),
                  "normalised action error, 16 steps (lower is better)", round(v, 4), round(ref, 4),
                  f"{note}; weights {mid}; {len(P)} steps of {len(A)} episodes, the {int(use.sum())} moving joints of {len(use)}; mean action {m:.4f}, repeating the last recorded "
                  f"command {h:.4f} ({'better' if h < v else 'worse'} than the model; the model does not get this command); median correlation over the joints "
                  f"{np.median(cor):.2f}{first}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--max-min", type=float, default=60)
    ap.add_argument("--rule", default="mean", choices=("mean", "hold"))
    ap.add_argument("--rescore", default="", help="run folder with actions.npz: score again, CPU only")
    a = ap.parse_args()
    mid, d, note = MODELS[a.model]
    if a.rescore:
        import json
        import shutil
        o = ROOT / "runs" / a.rescore
        P, f = np.load(o / "actions.npz")["pred"], o / "result_first.json"
        if not f.exists():
            shutil.copy(o / "result.json", f)
        r, (run, code) = json.loads(f.read_text()), (make_run(a.rescore, "P4_VLA", "S-infer", a.max_min), ROOT / "ext" / d)
        folder = "demo_data/gr1.PickNPlace" if a.model == "n16" else "demo_data/robot_sim.PickNPlace"
        return score(run, note, mid, recorded(code / folder), P, "differs" not in r["reason"], a.rule,
                     f"; scored again from the stored predictions, the first score counted resting joints: {r['value']} (reference {r['chance']}), fail")
    run, code = make_run(f"vla4_groot_{a.model}", "P4_VLA", "S-infer", a.max_min), ROOT / "ext" / d
    sys.path[:0] = [str(code), str(ROOT / "ext/pytorch3d_rot")]

    def go():
        try:
            predict, A = new(mid, code) if a.model == "n16" else old(mid, code, a.model)
            al = np.concatenate(A)
            use = al.std(0) > 1e-3
            P = []
            for e, x in enumerate(A):
                for t in range(0, len(x) - HZ, HZ):
                    torch.manual_seed(777)
                    P.append(predict(e, t)[:, use])
                run.log(e, steps=len(P) * HZ)
                if run.out_of_time():
                    break
            two = []
            for _ in range(2):
                torch.manual_seed(777)
                two.append(predict(0, 0))
        finally:
            clean_hf(mid)
        P = np.concatenate(P)
        np.savez_compressed(run.dir / "actions.npz", pred=P)
        return score(run, note, mid, A, P, np.allclose(*two, atol=1e-4), a.rule, gpu_note())
    guarded(run, note, go)


if __name__ == "__main__":
    main()
