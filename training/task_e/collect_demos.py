"""
Demo collection for ATEC 2026 Task E (Tabletop Manipulation).

CONFIRMED observation structure (from env log):
  obs["proprio"]              shape (24,)  = joint_pos(8) + joint_vel(8) + prev_actions(8)
  obs["image"]["ee_rgb"]      shape (480, 640, 3)  float32
  obs["image"]["ee_depth"]    shape (480, 640, 1)  float32 (metres)
  obs["image"]["video_rgb"]   shape (480, 640, 3)  float32
  obs["image"]["video_depth"] shape (480, 640, 1)  float32

Action: numpy array shape (8,) — direct to env.step(), NOT a dict.

Run (with GUI):
    python training/task_e/collect_demos.py --enable_cameras --n_demos 500 ^
        --out training/data/task_e_demos.h5 --img_size 64

Run (headless — saves GPU/CPU, recommended after first test):
    python training/task_e/collect_demos.py --headless --n_demos 500 ^
        --out training/data/task_e_demos.h5 --img_size 64

IMPORTANT — tune waypoints first:
    python scripts/view_task_e.py --enable_cameras
    Watch where the table, objects, and basket are, then edit the WP dict below.
"""

# ── AppLauncher MUST be first ─────────────────────────────────────────────────
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect Task E demonstrations")
parser.add_argument("--n_demos",  type=int, default=500)
parser.add_argument("--out",      type=str, default="training/data/task_e_demos.h5")
parser.add_argument("--task",     type=str, default="ATEC-TaskE-Piper")
parser.add_argument("--img_size", type=int, default=64)
parser.add_argument("--seed",     type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── All other imports after AppLauncher ───────────────────────────────────────
import os, sys, time
import numpy as np
import cv2
import h5py
import gymnasium as gym
import atec_rl_lab.tasks  # noqa — triggers gym.register() for all ATEC envs

# ── Constants (confirmed from env log) ───────────────────────────────────────
PROPRIO_DIM = 24   # joint_pos(8) + joint_vel(8) + prev_actions(8)
ACTION_DIM  = 8

JOINT_LIMITS = np.array([
    [-2.618,  2.618],   # J1
    [ 0.000,  3.140],   # J2
    [-2.967,  0.000],   # J3
    [-1.745,  1.745],   # J4
    [-1.745,  1.745],   # J5
    [-2.618,  2.618],   # J6
    [ 0.000,  0.080],   # gripper L
    [ 0.000,  0.080],   # gripper R
], dtype=np.float32)

# ── Waypoints ─────────────────────────────────────────────────────────────────
# Action = (target_joint_pos - home_joint_pos) * 2
# Home joint pos: [0, -1.2, 1.5, 0, -1.2, 0, -0.035, 0.035]
# Gripper open=[0,0]  close=[0.07,-0.07]
WP = {
    "home":      np.array([ 0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00]),
    "pre_grasp": np.array([ 0.70,  1.40, -1.60,  0.00,  1.40,  0.00,  0.00,  0.00]),
    "grasp":     np.array([ 0.70,  1.80, -1.40,  0.00,  1.80,  0.00,  0.00,  0.00]),
    "close":     np.array([ 0.70,  1.80, -1.40,  0.00,  1.80,  0.00,  0.07, -0.07]),
    "lift":      np.array([ 0.70,  1.20, -1.00,  0.00,  1.20,  0.00,  0.07, -0.07]),
    "pre_place": np.array([-1.50,  1.20, -1.00,  0.00,  1.20,  0.00,  0.07, -0.07]),
    "place":     np.array([-1.50,  1.70, -1.40,  0.00,  1.70,  0.00,  0.07, -0.07]),
    "open":      np.array([-1.50,  1.70, -1.40,  0.00,  1.70,  0.00,  0.00,  0.00]),
    "retreat":   np.array([ 0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00]),
}

SEQUENCE = [
    ("home",       20, False),
    ("pre_grasp",  30, True),
    ("grasp",      20, True),
    ("close",      15, False),
    ("lift",       20, False),
    ("pre_place",  25, False),
    ("place",      20, False),
    ("open",       15, False),
    ("retreat",    20, False),
]

# ── Image helpers ─────────────────────────────────────────────────────────────

def grab_rgbd(image_dict: dict, rgb_key: str, depth_key: str, img_size: int) -> np.ndarray:
    rgb   = image_dict.get(rgb_key)
    depth = image_dict.get(depth_key)

    if rgb is not None:
        r = to_np(rgb)
        if r.ndim == 4: r = r[0]
        if r.max() > 1.0: r = (r / 255.0)
        rgb_out = cv2.resize(r[:, :, :3].astype(np.float32), (img_size, img_size))
    else:
        rgb_out = np.zeros((img_size, img_size, 3), np.float32)

    if depth is not None:
        d = to_np(depth)
        if d.ndim == 4: d = d[0]
        if d.ndim == 3: d = d[:, :, 0]
        d_out = cv2.resize(np.clip(d / 3.0, 0, 1).astype(np.float32), (img_size, img_size))[:, :, None]
    else:
        d_out = np.zeros((img_size, img_size, 1), np.float32)

    return (np.concatenate([rgb_out, d_out], axis=2) * 255).astype(np.uint8)


def to_np(x):
    """Convert CUDA tensor or array safely to numpy."""
    if hasattr(x, 'cpu'):       # it's a torch tensor
        return x.detach().cpu().numpy()
    return np.asarray(x)

def parse_obs(obs) -> dict:
    if isinstance(obs, dict):
        prop_raw = obs.get("proprio", np.zeros(PROPRIO_DIM, np.float32))
        prop = to_np(prop_raw).flatten()
        if prop.shape[0] < PROPRIO_DIM:
            prop = np.pad(prop, (0, PROPRIO_DIM - prop.shape[0]))
        else:
            prop = prop[:PROPRIO_DIM]
        img_dict = obs.get("image", {})
    else:
        prop     = np.zeros(PROPRIO_DIM, np.float32)
        img_dict = {}
    return {"proprio": prop.astype(np.float32), "image": img_dict}


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(env, rng: np.random.Generator, img_size: int):
    """Run one scripted pick-and-place. Returns list of step dicts, or None."""
    try:
        raw = env.reset()
        obs_raw = raw[0] if isinstance(raw, tuple) else raw
    except Exception as e:
        print(f"  [episode] reset() failed: {e}")
        return None

    data  = []
    q_cur = WP["home"].copy()

    for wp_name, n_steps, add_noise in SEQUENCE:
        q_tgt = WP[wp_name].copy()
        if add_noise:
            noise = rng.normal(0.0, 0.30, size=6).astype(np.float32)
            noise[1] *= 0.4   # J2 less variation
            noise[2] *= 0.4   # J3 less variation
            noise[4] *= 0.4   # J5 less variation
            q_tgt[:6] = q_tgt[:6] + noise

        traj = np.linspace(q_cur, q_tgt, n_steps, dtype=np.float32)

        for i in range(n_steps):
            action = traj[i]                        # shape (8,)
            parsed = parse_obs(obs_raw)

            data.append({
                "proprio":  parsed["proprio"],
                "head_img": grab_rgbd(parsed["image"], "video_rgb",
                                      "video_depth", img_size),
                "ee_img":   grab_rgbd(parsed["image"], "ee_rgb",
                                      "ee_depth",    img_size),
                "action":   action.copy(),
            })

            try:
                # env.step() takes a numpy array directly — NOT a dict
                import torch
                action_tensor = torch.from_numpy(action).float().unsqueeze(0).to("cuda:0")
                step_result = env.step(action_tensor)
                obs_raw = step_result[0] if isinstance(step_result, (tuple, list)) \
                          else step_result
            except Exception as e:
                print(f"  [episode] step() failed at wp={wp_name} i={i}: {e}")
                return None

        q_cur = q_tgt.copy()

    return data if len(data) >= 40 else None


# ── HDF5 save ─────────────────────────────────────────────────────────────────

def save_episode(hf: h5py.File, idx: int, data: list):
    grp  = hf.create_group(f"episode_{idx:05d}")
    opts = dict(compression="gzip", compression_opts=4)
    grp.create_dataset("proprio",  data=np.stack([d["proprio"]   for d in data]), **opts)
    grp.create_dataset("actions",  data=np.stack([d["action"]    for d in data]), **opts)
    grp.create_dataset("head_img", data=np.stack([d["head_img"]  for d in data]), **opts)
    grp.create_dataset("ee_img",   data=np.stack([d["ee_img"]    for d in data]), **opts)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    rng = np.random.default_rng(args_cli.seed)

    print(f"\n[collect_demos] env={args_cli.task}")
    from isaaclab_tasks.utils import parse_env_cfg
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)

    
    print("[collect_demos] Environment ready.\n")

    n_ok = n_fail = 0
    t0 = time.time()
    print(f"[collect_demos] Target: {args_cli.n_demos} demos → {args_cli.out}")
    print(f"[collect_demos] img_size={args_cli.img_size}  proprio_dim={PROPRIO_DIM}")
    print("[collect_demos] NOTE: If failures continue, run view_task_e.py and tune WP dict.\n")

    with h5py.File(args_cli.out, "w") as hf:
        while n_ok < args_cli.n_demos:
            ep = run_episode(env, rng, args_cli.img_size)
            if ep is not None:
                save_episode(hf, n_ok, ep)
                n_ok += 1
                if n_ok % 10 == 0:
                    elapsed = time.time() - t0
                    eta = (args_cli.n_demos - n_ok) / max(n_ok / elapsed, 1e-6)
                    print(f"  [{n_ok:4d}/{args_cli.n_demos}] "
                          f"fail={n_fail}  ETA={eta:.0f}s")
            else:
                n_fail += 1
                if n_fail > 0 and n_fail % 20 == 0:
                    print(f"  [warn] {n_fail} failures so far. "
                          "Check WP waypoints or run view_task_e.py first.")
                if n_fail > args_cli.n_demos * 3:
                    print("[collect_demos] Too many failures — stopping.")
                    break

    env.close()
    elapsed = time.time() - t0
    mb = os.path.getsize(args_cli.out) / 1e6 if os.path.exists(args_cli.out) else 0
    print(f"\n[collect_demos] Done. ok={n_ok}  fail={n_fail}  "
          f"time={elapsed:.0f}s  file={mb:.0f}MB")
    simulation_app.close()


if __name__ == "__main__":
    main()
