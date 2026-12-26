"""Live Super Mario Bros player using ALL trained PPO weights (platonic representation + policy).

- Loads all trained PPO models from Super-mario-bros-PPO-pytorch-master/trained_models.
- Uses the PPO conv encoder latent (512-d) as the platonic world representation.
- Uses the PPO actor head for action selection (greedy, fast).
- Selects the matching world/stage weight from game info; falls back to world 1-1.
- Observation preprocessing matches training: grayscale 84x84 /255, skip-4 with max-pool.

Run live:  python -m grmi.mario_live
Headless:  python -m grmi.mario_live --test
"""
from __future__ import annotations
import sys, random, os, time
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None

from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

ACTIONS = SIMPLE_MOVEMENT
ACTION_NAMES = [str(a) for a in ACTIONS]
MARIO_PPO_WEIGHTS_DIR = r"C:\Users\ola\downloads\Super-mario-bros-PPO-pytorch-master\trained_models"
WEIGHTS_LOG = os.path.join(os.path.dirname(__file__), "mario_ppo_play_stats.npz")


def make_env():
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    env = gym_super_mario_bros.make("SuperMarioBros-v0")
    return JoypadSpace(env, ACTIONS)


class PPO(nn.Module if nn is not None else object):
    def __init__(self, num_inputs, num_actions):
        if nn is None:
            return
        super(PPO, self).__init__()
        self.conv1 = nn.Conv2d(num_inputs, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.linear = nn.Linear(32 * 6 * 6, 512)
        self.critic_linear = nn.Linear(512, 1)
        self.actor_linear = nn.Linear(512, num_actions)

    def encode(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        return self.linear(x.view(x.size(0), -1))  # 512-d platonic latent

    def forward(self, x):
        z = self.encode(x)
        return self.actor_linear(z), self.critic_linear(z), z


def process_frame(frame):
    # same as PPO project: RGB->gray, resize 84x84, /255, shape [1,84,84]
    if frame is None:
        return np.zeros((1, 84, 84), dtype=np.float32)
    g = frame.mean(axis=2).astype(np.float32)  # grayscale
    ys = (np.linspace(0, g.shape[0] - 1, 84)).astype(np.int32)
    xs = (np.linspace(0, g.shape[1] - 1, 84)).astype(np.int32)
    g = g[np.ix_(ys, xs)] / 255.0
    return g[None, :, :].astype(np.float32)


class SkipFrameStack:
    """Matches PPO training: skip=4, max-pool last 2 frames, stack of 4."""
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
            obs = out[0]
            total_reward += float(out[1])
            done = bool(out[2]) if len(out) > 2 else False
            info = out[-1] if isinstance(out[-1], dict) else {}
            state = process_frame(obs)
            if i >= self.skip / 2:
                last_states.append(state)
            if done:
                break
        if done:
            # don't auto-reset here; caller handles reset (keeps control)
            if last_states:
                max_state = np.max(np.concatenate(last_states, 0), 0)
            else:
                max_state = process_frame(obs)[0]
            self.states[:-1] = self.states[1:]
            self.states[-1] = max_state
            return self.states[None, :, :, :].astype(np.float32), total_reward, True, info, obs
        max_state = np.max(np.concatenate(last_states, 0), 0)
        self.states[:-1] = self.states[1:]
        self.states[-1] = max_state
        return self.states[None, :, :, :].astype(np.float32), total_reward, False, info, obs


class AllWeightsAgent:
    def __init__(self, weights_dir=MARIO_PPO_WEIGHTS_DIR, device=None):
        self.device = device or (torch.device("cuda") if (torch and torch.cuda.is_available()) else torch.device("cpu"))
        self.models = {}  # (world,stage) -> PPO
        self.sources = []
        self.active_key = (1, 1)
        self.active_name = "none"
        self.last_latent_norm = 0.0
        self.last_value = 0.0
        self.load_all(weights_dir)

    def load_all(self, weights_dir):
        if torch is None or nn is None or not os.path.isdir(weights_dir):
            print("[mario] torch/weights unavailable", flush=True)
            return
        files = [f for f in sorted(os.listdir(weights_dir)) if f.startswith("ppo_super_mario_bros_") and os.path.isfile(os.path.join(weights_dir, f))]
        for fname in files:
            # parse world_stage
            parts = fname.replace("ppo_super_mario_bros_", "").split("_")
            if len(parts) < 2:
                continue
            try:
                w, s = int(parts[0]), int(parts[1])
            except Exception:
                continue
            path = os.path.join(weights_dir, fname)
            try:
                model = PPO(4, len(ACTIONS))
                sd = torch.load(path, map_location=self.device)
                model.load_state_dict(sd)
                model.to(self.device).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                self.models[(w, s)] = model
                self.sources.append(fname)
            except Exception as e:
                print(f"[mario] skip weight {fname}: {e}", flush=True)
        print(f"[mario] loaded {len(self.models)} trained PPO weights (all worlds/stages) from {weights_dir}", flush=True)

    def select_model(self, info):
        w = int(info.get("world", 1) or 1)
        s = int(info.get("stage", 1) or 1)
        key = (w, s)
        if key in self.models:
            self.active_key = key
            self.active_name = f"ppo_super_mario_bros_{w}_{s}"
            return self.models[key]
        # fallback preference: same world stage 1, then 1-1
        for cand in [(w, 1), (1, 1)]:
            if cand in self.models:
                self.active_key = cand
                self.active_name = f"ppo_super_mario_bros_{cand[0]}_{cand[1]} (fallback for {w}-{s})"
                return self.models[cand]
        # any
        if self.models:
            k = sorted(self.models.keys())[0]
            self.active_key = k
            self.active_name = f"ppo_super_mario_bros_{k[0]}_{k[1]} (fallback)"
            return self.models[k]
        return None

    def act(self, state_np, info):
        model = self.select_model(info)
        if model is None:
            return 1, 0.0, 0.0  # default RIGHT
        state = torch.from_numpy(state_np).to(self.device)
        with torch.no_grad():
            logits, value, z = model(state)
            policy = F.softmax(logits, dim=1)
            action = int(torch.argmax(policy, dim=1).item())
            self.last_latent_norm = float(z.norm(dim=1).item())
            self.last_value = float(value.squeeze().item())
        return action, self.last_latent_norm, self.last_value


def run_live():
    import tkinter as tk
    from PIL import Image, ImageTk

    env = make_env()
    agent = AllWeightsAgent()
    stacker = SkipFrameStack(skip=4)

    root = tk.Tk(); root.title("Super Mario PPO (ALL trained weights, platonic latent) — LIVE")
    canvas = tk.Canvas(root, width=512, height=480, bg="#000", highlightthickness=0); canvas.pack(side="left")
    side = tk.Frame(root, bg="#0b1020", width=380); side.pack(side="right", fill="y")
    tk.Label(side, text="MARIO PPO — ALL TRAINED WEIGHTS", fg="#7cf4a5", bg="#0b1020", font=("Consolas",12,"bold")).pack(pady=6)
    panel = tk.Label(side, text="starting…", fg="#d7e2ff", bg="#0b1020", font=("Consolas",10), anchor="nw", justify="left")
    panel.pack(padx=8, anchor="nw")

    out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
    info = {}
    state = stacker.reset(obs)
    ui = {"img": None, "running": True, "steps": 0, "episodes": 1, "wins": 0, "deaths": 0, "best_x": 0, "last_reward": 0.0, "action": 0}

    def reset_episode():
        nonlocal obs, info, state
        out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
        info = {}
        state = stacker.reset(obs)

    def tick():
        nonlocal obs, info, state
        if not ui["running"]:
            return
        # run a few decisions per UI tick for speed
        for _ in range(2):
            action, z_norm, val = agent.act(state, info)
            ui["action"] = action
            next_state, reward, done, info, obs = stacker.step(env, action)
            state = next_state
            ui["steps"] += 1
            ui["last_reward"] = reward
            x = int(info.get("x_pos", 0))
            ui["best_x"] = max(ui["best_x"], x)
            if info.get("flag_get"):
                ui["wins"] += 1
                ui["episodes"] += 1
                reset_episode()
                break
            if done:
                ui["deaths"] += 1
                ui["episodes"] += 1
                reset_episode()
                break

        img = Image.fromarray(obs).resize((512, 480))
        ui["img"] = ImageTk.PhotoImage(img)
        canvas.delete("all"); canvas.create_image(0, 0, image=ui["img"], anchor="nw")
        action = ui["action"]
        panel.config(text=(
            f"world-stage: {info.get('world','?')}-{info.get('stage','?')}  status: {info.get('status','?')}\n"
            f"x_pos: {info.get('x_pos','?')}  best_x: {ui['best_x']}  flag: {info.get('flag_get', False)}\n"
            f"coins: {info.get('coins','?')}  score: {info.get('score','?')}  time: {info.get('time','?')}\n"
            f"episodes: {ui['episodes']}  wins: {ui['wins']}  deaths: {ui['deaths']}\n\n"
            f"active weight: {agent.active_name}\n"
            f"weights loaded: {len(agent.models)} / {len(agent.sources)}\n"
            f"action: {ACTION_NAMES[action]}\n"
            f"platonic latent |z|: {agent.last_latent_norm:.2f}  value: {agent.last_value:.3f}\n"
            f"last reward: {ui['last_reward']:.2f}\n\n"
            f"Platonic = PPO conv encoder latent (512-d)\nfrom ALL trained world/stage weights.\nPolicy = PPO actor head (argmax, fast)."
        ))
        root.after(1, tick)

    def on_close():
        ui["running"] = False
        try: env.close()
        except Exception: pass
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    tick(); root.mainloop()


def test(max_steps=8000):
    env = make_env()
    agent = AllWeightsAgent()
    stacker = SkipFrameStack(skip=4)
    out = env.reset(); obs = out[0] if isinstance(out, tuple) else out
    info = {}
    state = stacker.reset(obs)
    total = 0.0
    for step in range(max_steps):
        action, z_norm, val = agent.act(state, info)
        state, reward, done, info, obs = stacker.step(env, action)
        total += reward
        if info.get('flag_get'):
            print('FLAG world', info.get('world'), 'stage', info.get('stage'), 'x', info.get('x_pos'), 'steps', step)
            out = env.reset(); obs = out[0] if isinstance(out, tuple) else out; info={}; state=stacker.reset(obs)
        if done and not info.get('flag_get'):
            print('DEAD world', info.get('world'), 'stage', info.get('stage'), 'x', info.get('x_pos'), 'steps', step)
            out = env.reset(); obs = out[0] if isinstance(out, tuple) else out; info={}; state=stacker.reset(obs)
        if step % 500 == 0:
            print('step', step, 'world', info.get('world'), 'stage', info.get('stage'), 'x', info.get('x_pos'), 'active', agent.active_name, 'z', round(z_norm,2))
    env.close()
    print('done total_reward', total)


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        run_live()
