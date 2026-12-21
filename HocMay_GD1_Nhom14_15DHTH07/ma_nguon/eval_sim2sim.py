import glob
import collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax
import jax.numpy as jp
import mujoco
from brax.training import checkpoint as brax_ckpt
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.acme import running_statistics
from mujoco_playground import locomotion

ENV_NAME = "G1JoystickFlatTerrain"

ckpt_dirs = sorted(glob.glob("/content/mjppo_logs/seed0/*/checkpoints/[0-9]*"))
if not ckpt_dirs:
    raise FileNotFoundError("Chưa có checkpoint trong /content/mjppo_logs/seed0/")
CKPT_PATH = ckpt_dirs[-1]
print(f"Đang nạp checkpoint từ: {CKPT_PATH}", flush=True)

env = locomotion.load(ENV_NAME, config_overrides={"impl": "jax"})
obs_size = env.observation_size
act_size = env.action_size

params = brax_ckpt.load(CKPT_PATH)

ppo_network_norm = ppo_networks.make_ppo_networks(
    observation_size=obs_size,
    action_size=act_size,
    preprocess_observations_fn=running_statistics.normalize,
    policy_hidden_layer_sizes=(512, 256, 128),
    value_hidden_layer_sizes=(512, 256, 128),
    policy_obs_key="state",
    value_obs_key="privileged_state",
)
make_inference_fn = ppo_networks.make_inference_fn(ppo_network_norm)
inference_fn = make_inference_fn(params, deterministic=True)
jit_policy = jax.jit(inference_fn)
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)


def evaluate_mujoco_c(mass_scale=1.0, friction_scale=1.0, delay_steps=0, num_episodes=3, max_steps=1000):
    eval_env = locomotion.load(ENV_NAME, config_overrides={"impl": "jax"})
    mj_model = eval_env.mj_model

    mj_model.body_mass[:] *= mass_scale
    mj_model.geom_friction[:, 0] *= friction_scale

    n_substeps = int(round(eval_env.dt / mj_model.opt.timestep))
    episode_rewards = []

    for ep in range(num_episodes):
        rng = jax.random.PRNGKey(ep + 100)
        state = jit_reset(rng)

        mj_data = mujoco.MjData(mj_model)
        mj_data.qpos[:] = np.array(state.data.qpos)
        mj_data.qvel[:] = np.array(state.data.qvel)
        mujoco.mj_forward(mj_model, mj_data)

        action_buffer = collections.deque(
            [np.zeros(act_size, dtype=np.float32) for _ in range(delay_steps + 1)],
            maxlen=delay_steps + 1,
        )

        ep_reward = 0.0
        for step in range(max_steps):
            rng, act_rng = jax.random.split(rng)
            raw_action, _ = jit_policy(state.obs, act_rng)
            action_buffer.append(np.array(raw_action, dtype=np.float32))
            delayed_action = action_buffer[0]

            # Bước mô phỏng vật lý bằng bộ giải MuJoCo C (CPU)
            mj_data.ctrl[:] = delayed_action * eval_env._config.action_scale + eval_env._default_pose
            for _ in range(n_substeps):
                mujoco.mj_step(mj_model, mj_data)

            # Tính reward và observation qua hàm step đã JIT
            new_data = state.data.replace(
                qpos=jp.array(mj_data.qpos),
                qvel=jp.array(mj_data.qvel),
                ctrl=jp.array(mj_data.ctrl),
                time=jp.array(mj_data.time),
            )
            state = jit_step(state.replace(data=new_data), jp.array(delayed_action))
            ep_reward += float(state.reward)

            if float(state.done) > 0.5:
                break

        episode_rewards.append(ep_reward)

    return float(np.mean(episode_rewards)), float(np.std(episode_rewards))


def run_sim2sim_sweep():
    scenarios = [
        ("Baseline (MuJoCo C)", "None", "Default MJX policy on MuJoCo C", 1.0, 1.0, 0),
        ("Mass +20%", "Mass", "+20% link mass", 1.2, 1.0, 0),
        ("Mass -20%", "Mass", "-20% link mass", 0.8, 1.0, 0),
        ("Friction +20%", "Friction", "+20% ground friction", 1.0, 1.2, 0),
        ("Friction -20%", "Friction", "-20% ground friction", 1.0, 0.8, 0),
        ("Delay 1-step", "Control Delay", "1 step control delay", 1.0, 1.0, 1),
        ("Delay 2-step", "Control Delay", "2 steps control delay", 1.0, 1.0, 2),
        ("Delay 3-step", "Control Delay", "3 steps control delay", 1.0, 1.0, 3),
    ]

    results = []
    baseline_reward = None

    for name, p_type, setting, m_scale, f_scale, delay in scenarios:
        mean_r, std_r = evaluate_mujoco_c(m_scale, f_scale, delay, num_episodes=3)
        if baseline_reward is None:
            baseline_reward = mean_r
        diff_pct = ((mean_r - baseline_reward) / abs(baseline_reward)) * 100.0
        results.append({
            "Condition": name,
            "Perturbation_Type": p_type,
            "Setting": setting,
            "Mean_Episode_Reward": round(mean_r, 3),
            "Std_Reward": round(std_r, 3),
            "Change_vs_Baseline_Pct": round(diff_pct, 2),
        })
        print(f"Xong [{name}]: Mean Reward = {mean_r:.3f} ± {std_r:.3f} ({diff_pct:+.2f}%)", flush=True)

    df = pd.DataFrame(results)
    df.to_csv("/content/sim2sim_results.csv", index=False)
    print("\n=== BẢNG KẾT QUẢ ĐÁNH GIÁ SIM2SIM THỰC TẾ ===", flush=True)
    print(df.to_string(index=False), flush=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = ["#4C72B0" if x.startswith("Baseline") else "#C44E52" if "Delay" in x else "#55A868" for x in df["Condition"]]

    ax1.bar(df["Condition"], df["Mean_Episode_Reward"], yerr=df["Std_Reward"], capsize=4, color=colors, alpha=0.9)
    ax1.axhline(baseline_reward, color="black", linestyle="--", linewidth=1, label=f"Baseline ({baseline_reward:.2f})")
    ax1.set_title("Mean Episode Reward trên MuJoCo C (3 episodes)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Mean Episode Reward")
    ax1.tick_params(axis="x", rotation=35)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.bar(df["Condition"], df["Change_vs_Baseline_Pct"], color=colors, alpha=0.9)
    ax2.axhline(0, color="black", linewidth=1)
    ax2.set_title("Mức biến động hiệu năng so với Baseline (%)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Thay đổi (%)")
    ax2.tick_params(axis="x", rotation=35)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.suptitle("Đánh giá Sim2Sim thực tế: MJX -> MuJoCo C (G1JoystickFlatTerrain - Seed 0)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("/content/Sim2Sim_BieuDo.png", dpi=200)
    plt.show()

if __name__ == "__main__":
    run_sim2sim_sweep()
