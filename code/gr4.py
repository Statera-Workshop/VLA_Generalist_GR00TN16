"""gr4.py - NVIDIA Isaac GR00T N1, N1.5 and N1.6, the authors' weights and code on the authors' demonstration episodes, first-pass check (S-infer).

    python p4/gr4.py --model n15      # n1 n15 n16
Data: the 5 recorded Fourier GR1 pick-and-place episodes shipped with the authors' repository (Apache 2.0). From every 16th frame the model gets the camera image,
the joint state and the instruction and predicts 16 steps; all steps are compared with the recorded actions of both arms and hands (open loop).
Metric: mean absolute error, every joint divided by its standard deviation over the episodes (joints that hardly move are left out), lower is better.
Reference, fixed before the run: the better of the mean action and of holding the last commanded joint values. Pass: below it and equal outputs for the same noise.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    mid, d, note = MODELS[a.model]
    run, code = make_run(f"vla4_groot_{a.model}", "P4_VLA", "S-infer", a.max_min), ROOT / "ext" / d
    sys.path[:0] = [str(code), str(ROOT / "ext/pytorch3d_rot")]

    def go():
        try:
            predict, A = new(mid, code) if a.model == "n16" else old(mid, code, a.model)
            al = np.concatenate(A)
            mu, sd = al.mean(0), al.std(0)
            use = sd > 1e-3
            P, R, H = [], [], []
            for e, x in enumerate(A):
                for t in range(0, len(x) - HZ, HZ):
                    torch.manual_seed(777)
                    p = predict(e, t)
                    P.append(p[:, use])
                    R.append(x[t:t + HZ, use])
                    H.append(np.repeat(x[max(t - 1, 0)][None, use], HZ, 0))                                       # the command given one step earlier
                run.log(e, error=float(np.mean([np.abs(p - r).__truediv__(sd[use]).mean() for p, r in zip(P, R)])))
                if run.out_of_time():
                    break
            two = []
            for _ in range(2):
                torch.manual_seed(777)
                two.append(predict(0, 0))
        finally:
            clean_hf(mid)
        P, R, H, s = np.concatenate(P), np.concatenate(R), np.concatenate(H), sd[use]
        v, m, h = (float((np.abs(q - R) / s).mean()) for q in (P, mu[use][None], H))
        np.savez_compressed(run.dir / "actions.npz", pred=P, true=R)
        cor = np.array([np.corrcoef(P[:, i], R[:, i])[0, 1] for i in range(P.shape[1])])
        same, ref = np.allclose(*two, atol=1e-4), min(m, h)
        ok = same and v < ref
        return finish(run, "pass" if ok else "fail", "stable, below the reference" if ok else ("repeated output differs" if not same else "not below the reference"),
                      "normalised action error, 16 steps (lower is better)", round(v, 4), round(ref, 4),
                      f"{note}; weights {mid}; {len(P)} steps of {len(A)} episodes, {int(use.sum())} moving joints of {len(use)}; mean action {m:.4f}, holding the last "
                      f"command {h:.4f}; median correlation over the joints {np.nanmedian(cor):.2f}{gpu_note()}")
    guarded(run, note, go)


if __name__ == "__main__":
    main()
