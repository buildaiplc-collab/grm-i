"""GRM-I Mario: frozen PPO platonic representation + GRM-I adelic CTM world model.

- Platonic representation: 512-d latent from ALL trained PPO weights (encoder averaged).
  PPO weights are frozen (no weight disturbed).
- Policy: frozen PPO actor head for the matching world/stage (solves well).
- GRM-I: Adelic NLM CTM world model predicts next platonic latent + reward from (z, action).
  Only GRM-I world-model params learn online; PPO weights untouched.

Run: python -m grmi.mario_grmi_live
"""
from __future__ import annotations
import os, sys
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = nn = F = None

from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from .pong_live import AdelicNLMOnline as AdelicNLM

ACTIONS = SIMPLE_MOVEMENT
ACTION_NAMES = [str(a) for a in ACTIONS]
MARIO_PPO_WEIGHTS_DIR = r"C:\Users\ola\downloads\Super-mario-bros-PPO-pytorch-master\trained_models"


def make_env():
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    env = gym_super_mario_bros.make("SuperMarioBros-v0")
    return JoypadSpace(env, ACTIONS)


class PPO(nn.Module if nn is not None else object):
    def __init__(self, num_inputs, num_actions):
        if nn is None: return
        super().__init__()
        self.conv1 = nn.Conv2d(num_inputs, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.linear = nn.Linear(32 * 6 * 6, 512)
        self.critic_linear = nn.Linear(512, 1)
        self.actor_linear = nn.Linear(512, num_actions)

    def encode(self, x):
        x = F.relu(self.conv1(x)); x = F.relu(self.conv2(x)); x = F.relu(self.conv3(x)); x = F.relu(self.conv4(x))
        return self.linear(x.view(x.size(0), -1))

    def forward(self, x):
        z = self.encode(x)
        return self.actor_linear(z), self.critic_linear(z), z


def process_frame(frame):
    if frame is None:
        return np.zeros((1, 84, 84), dtype=np.float32)
    g = frame.mean(axis=2).astype(np.float32)
    ys = (np.linspace(0, g.shape[0] - 1, 84)).astype(np.int32)
    xs = (np.linspace(0, g.shape[1] - 1, 84)).astype(np.int32)
    g = g[np.ix_(ys, xs)] / 255.0
    return g[None, :, :].astype(np.float32)


class SkipFrameStack:
    def __init__(self, skip=4):
        self.skip = skip
        self.states = np.zeros((skip, 84, 84), dtype=np.float32)

    def reset(self, obs):
        state = process_frame(obs)
        self.states = np.concatenate([state for _ in range(self.skip)], 0)
        return self.states[None, :, :, :].astype(np.float32)

    def step(self, env, action):
        total_reward = 0.0
        last_states = []
        done = False
        info = {}
        obs = None
        for i in range(self.skip):
            out = env.step(action)
            obs = out[0]; total_reward += float(out[1])
            done = bool(out[2]) if len(out) > 2 else False
            info = out[-1] if isinstance(out[-1], dict) else {}
            st = process_frame(obs)
            if i >= self.skip / 2:
                last_states.append(st)
            if done:
                break
        max_state = np.max(np.concatenate(last_states, 0), 0) if last_states else process_frame(obs)[0]
        self.states[:-1] = self.states[1:]
        self.states[-1] = max_state
        return self.states[None, :, :, :].astype(np.float32), total_reward, done, info, obs


class FrozenPlatonicPPO:
    """All trained PPO weights loaded; encoder averaged for platonic rep; per-world actors frozen for play."""
    def __init__(self, weights_dir=MARIO_PPO_WEIGHTS_DIR):
        self.device = torch.device("cpu")
        self.models = {}
        self.sources = []
        self.encoder = PPO(4, len(ACTIONS)).to(self.device)
        self.active_name = "none"
        self.last_z = np.zeros(512, dtype=np.float32)
        self.last_value = 0.0
        self._load(weights_dir)

    def _load(self, weights_dir):
        if torch is None or not os.path.isdir(weights_dir):
            return
        files = [f for f in sorted(os.listdir(weights_dir)) if f.startswith("ppo_super_mario_bros_") and os.path.isfile(os.path.join(weights_dir, f))]
        enc_keys = set(self.encoder.state_dict().keys())
        used_enc = []
        world_1_1_sd = None
        for fname in files:
            parts = fname.replace("ppo_super_mario_bros_", "").split("_")
            if len(parts) < 2: continue
            try:
                w, s = int(parts[0]), int(parts[1])
            except Exception:
                continue
            path = os.path.join(weights_dir, fname)
            try:
                sd = torch.load(path, map_location=self.device)
                # per-world full model (frozen) for action solving
                m = PPO(4, len(ACTIONS))
                m.load_state_dict(sd)
                m.to(self.device).eval()
                for p in m.parameters(): p.requires_grad_(False)
                self.models[(w, s)] = m
                self.sources.append(fname)
                if (w, s) == (1, 1):
                    world_1_1_sd = sd
                used_enc.append(fname)
            except Exception as e:
                print("[mario_grmi] skip", fname, e, flush=True)
        # Platonic representation from WORLD 1-1 only (as requested), frozen.
        if world_1_1_sd is not None:
            self.encoder.load_state_dict(world_1_1_sd, strict=True)
            src = "world_1_1"
        elif used_enc:
            # fallback: first available
            first = sorted(self.models.keys())[0]
            self.encoder.load_state_dict(self.models[first].state_dict(), strict=True)
            src = f"world_{first[0]}_{first[1]} (fallback)"
        else:
            src = "none"
        self.encoder.eval()
        for p in self.encoder.parameters(): p.requires_grad_(False)
        self.platonic_source = src
        print(f"[mario_grmi] frozen PPO weights loaded: {len(self.models)} world models; platonic representation from {src}", flush=True)

    def select_model(self, info):
        w = int(info.get("world", 1) or 1); s = int(info.get("stage", 1) or 1)
        for cand in [(w, s), (w, 1), (1, 1)]:
            if cand in self.models:
                self.active_name = f"ppo_super_mario_bros_{cand[0]}_{cand[1]}" + ("" if cand==(w,s) else f" (fallback for {w}-{s})")
                return self.models[cand]
        if self.models:
            k = sorted(self.models.keys())[0]
            self.active_name = f"ppo_super_mario_bros_{k[0]}_{k[1]} (fallback)"
            return self.models[k]
        return None

    @torch.no_grad()
    def encode_platonic(self, state_np):
        x = torch.from_numpy(state_np).to(self.device)
        z = self.encoder.encode(x).squeeze(0).cpu().numpy().astype(np.float32)
        z = z / (np.linalg.norm(z) + 1e-6)
        self.last_z = z
        return z

    @torch.no_grad()
    def act(self, state_np, info):
        model = self.select_model(info)
        if model is None:
            return 1, np.zeros(512, dtype=np.float32), 0.0
        x = torch.from_numpy(state_np).to(self.device)
        logits, value, z = model(x)
        action = int(torch.argmax(F.softmax(logits, dim=1), dim=1).item())
        z = z.squeeze(0).cpu().numpy().astype(np.float32)
        z = z / (np.linalg.norm(z) + 1e-6)
        self.last_z = z
        self.last_value = float(value.squeeze().item())
        return action, z, self.last_value


class GRMIWorldModel:
    """GRM-I CTM-style world model (every NLM = Adelic NLM). Predicts next latent delta + reward.

    No PPO weights disturbed. Learns online from transitions.
    """
    def __init__(self, z_dim=32, n_actions=len(ACTIONS), seed=0):
        self.z_dim = z_dim
        self.n_actions = n_actions
        self.in_dim = z_dim + n_actions
        self.out_dim = z_dim + 1  # predicted next-latent (compressed) + reward
        # Small adelic CTM: a few NLMs with shared readout
        self.n_neurons = 8
        self.nlms = [AdelicNLM(history_len=8, seed=seed + i) for i in range(self.n_neurons)]
        self.W_syn = (np.random.default_rng(seed).standard_normal((self.n_neurons, self.n_neurons + self.in_dim)).astype(np.float32) * 0.2)
        self.b_syn = np.zeros(self.n_neurons, dtype=np.float32)
        self.z = np.zeros(self.n_neurons, dtype=np.float32)
        rng = np.random.default_rng(seed + 99)
        self.W_out = rng.standard_normal((self.out_dim, self.n_neurons + self.in_dim)).astype(np.float32) * 0.05
        self.b_out = np.zeros(self.out_dim, dtype=np.float32)
        self.last_pred = np.zeros(self.out_dim, dtype=np.float32)
        self.last_err = 0.0
        self.steps = 0

    def _act_onehot(self, action):
        v = np.zeros(self.n_actions, dtype=np.float32)
        v[int(action) % self.n_actions] = 1.0
        return v

    def _compress_z(self, z512):
        # fixed random projection to keep GRM-I small/fast; deterministic
        # use simple chunk means to 32 dims (no extra weights to manage)
        return z512.reshape(self.z_dim, -1).mean(axis=1).astype(np.float32)

    def forward(self, z512, action, update_state=True):
        obs = np.concatenate([self._compress_z(z512), self._act_onehot(action)]).astype(np.float32)
        for _ in range(2):  # ticks
            pre = np.tanh(self.W_syn @ np.concatenate([self.z, obs]).astype(np.float32) + self.b_syn).astype(np.float32)
            for i, nlm in enumerate(self.nlms):
                out = nlm.forward(pre[i], update_state=update_state)
                if isinstance(out, dict):
                    y = out['y']
                elif isinstance(out, (tuple, list)):
                    y = out[0]
                else:
                    y = out
                self.z[i] = float(y)
        feat = np.concatenate([self.z, obs]).astype(np.float32)
        pred = (self.W_out @ feat + self.b_out).astype(np.float32)
        pred = np.tanh(pred)
        self.last_pred = pred
        return pred, feat, obs

    def learn(self, z512, action, next_z512, reward):
        pred, feat, _obs = self.forward(z512, action, update_state=False)
        target = np.concatenate([self._compress_z(next_z512), np.array([np.tanh(reward / 10.0)], dtype=np.float32)]).astype(np.float32)
        err = target - pred
        self.last_err = float(np.mean(np.abs(err)))
        # simple local update on readout only (fast, stable); NLMs keep adelic dynamics
        lr = 0.001
        self.W_out += lr * np.outer(err, feat)
        self.b_out += lr * err
        self.steps += 1
        return self.last_err


def run_live():
    import tkinter as tk
    from PIL import Image, ImageTk

    env = make_env()
    ppo = FrozenPlatonicPPO()
    wm = GRMIWorldModel(z_dim=32, n_actions=len(ACTIONS))
    stacker = SkipFrameStack(skip=4)

    root = tk.Tk(); root.title("GRM-I Mario (frozen PPO platonic + adelic world model)")
    canvas = tk.Canvas(root, width=512, height=480, bg="#000", highlightthickness=0); canvas.pack(side="left")
    side = tk.Frame(root, bg="#0b1020", width=390); side.pack(side="right", fill="y")
    tk.Label(side, text="GRM-I MARIO", fg="#7cf4a5", bg="#0b1020", font=("Consolas",12,"bold")).pack(pady=6)
    panel = tk.Label(side, text="starting…", fg="#d7e2ff", bg="#0b1020", font=("Consolas",10), anchor="nw", justify="left")
    panel.pack(padx=8, anchor="nw")

    out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
    info = {}
    state = stacker.reset(obs)
    # initial platonic z
    z = ppo.encode_platonic(state)
    ui = {"img": None, "running": True, "steps": 0, "episodes": 1, "wins": 0, "deaths": 0, "best_x": 0, "action": 0, "last_reward": 0.0}

    def reset_episode():
        nonlocal obs, info, state, z
        out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
        info = {}
        state = stacker.reset(obs)
        z = ppo.encode_platonic(state)
        wm.z[:] = 0.0

    def tick():
        nonlocal obs, info, state, z
        if not ui["running"]: return
        for _ in range(2):
            action, z_cur, val = ppo.act(state, info)  # frozen PPO policy (solves well), no weights disturbed
            ui["action"] = action
            next_state, reward, done, info, obs = stacker.step(env, action)
            next_z = ppo.encode_platonic(next_state)
            # No training. GRM-I uses frozen platonic representation directly.
            wm.forward(z_cur, action, update_state=False)
            wm.steps += 1
            state = next_state
            z = next_z
            ui["steps"] += 1
            ui["last_reward"] = reward
            x = int(info.get("x_pos", 0))
            ui["best_x"] = max(ui["best_x"], x)
            if info.get("flag_get"):
                ui["wins"] += 1; ui["episodes"] += 1; reset_episode(); break
            if done:
                ui["deaths"] += 1; ui["episodes"] += 1; reset_episode(); break

        img = Image.fromarray(obs).resize((512, 480))
        ui["img"] = ImageTk.PhotoImage(img)
        canvas.delete("all"); canvas.create_image(0, 0, image=ui["img"], anchor="nw")
        panel.config(text=(
            f"world-stage: {info.get('world','?')}-{info.get('stage','?')}  status: {info.get('status','?')}\n"
            f"x_pos: {info.get('x_pos','?')}  best_x: {ui['best_x']}  flag: {info.get('flag_get', False)}\n"
            f"coins: {info.get('coins','?')}  score: {info.get('score','?')}  time: {info.get('time','?')}\n"
            f"episodes: {ui['episodes']}  wins: {ui['wins']}  deaths: {ui['deaths']}\n\n"
            f"active frozen PPO: {ppo.active_name}\n"
            f"platonic |z|: {float(np.linalg.norm(ppo.last_z)):.2f} (512-d, frozen)\n"
            f"action: {ACTION_NAMES[ui['action']]}\n"
            f"ppo value: {ppo.last_value:.3f}  reward: {ui['last_reward']:.2f}\n\n"
            f"GRM-I (adelic CTM, NO training, NO PPO weight disturbed):\n"
            f"  forward passes: {wm.steps}  neurons: {wm.n_neurons}  ticks: 2  z_dim: {wm.z_dim}\n\n"
            f"Platonic rep = WORLD 1-1 PPO encoder (frozen).\n"
            f"Policy = frozen PPO actor (solves well).\n"
            f"Training skipped entirely."
        ))
        root.after(1, tick)

    def on_close():
        ui["running"] = False
        try: env.close()
        except Exception: pass
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    tick(); root.mainloop()


if __name__ == "__main__":
    run_live()
