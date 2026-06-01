import argparse
import os
import math
import pickle
import shutil
from importlib import metadata

try:
    if int(metadata.version("rsl-rl-lib").split(".")[0]) < 5:
        raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError("Please install 'rsl-rl-lib>=5.0.0'.") from e
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

from dodo_env import DodoEnv


def get_train_cfg(exp_name):
    train_cfg_dict = {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
        },
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["policy"],
        },
        "num_steps_per_env": 24,
        "save_interval": 100,
        "run_name": exp_name,
        "logger": "tensorboard",
    }

    return train_cfg_dict


def get_cfgs():
    
    env_cfg = {
    "num_actions": 8,

    "default_joint_angles": {
        "hip_right": 0.0,
        "upper_leg_right": 0.25,
        "lower_leg_right": -0.5,
        "foot_right": 0.25,

        "hip_left": 0.0,
        "upper_leg_left": 0.25,
        "lower_leg_left": -0.5,
        "foot_left": 0.25,
    },

    "joint_names": [
        "hip_right",
        "upper_leg_right",
        "lower_leg_right",
        "foot_right",

        "hip_left",
        "upper_leg_left",
        "lower_leg_left",
        "foot_left",
    ],

    # PD
    "kp": 300.0,
    "kd": 30.0,

    # termination
    "termination_if_roll_greater_than": 30,
    "termination_if_pitch_greater_than": 30,

    # base pose
    "base_init_pos": [0.0, 0.0, 0.50],
    "base_init_quat": [1.0, 0.0, 0.0, 0.0],

    "episode_length_s": 20.0,
    "resampling_time_s": 4.0,

    "action_scale": 0.25,
    "simulate_action_latency": True,
    "clip_actions": 100.0,
}
    obs_cfg = {
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }
    reward_cfg = {
    "tracking_sigma": 0.25,

    "base_height_target": 0.50,

   "reward_scales": {

    # motion (dominant but controlled)
        #"forward_progress": 2.0,
        "tracking_lin_vel": 5.0,
        "tracking_ang_vel": 0.5,

        # stability (NOW IMPORTANT)
        "alive": 3.0,
        "base_height": 0.8,
        "ang_vel_stability": 0.6,
        "lin_vel_z": 0.3,

        # light orientation control
        "orientation_stability": 0.6,
        "heading_alignment": 0.5,

        # smoothness
        "action_rate": 0.05,
        "similar_to_default": 0.02,
        "upright_velocity": 0.0,
        "no_yaw_drift": 0.4,
    },
    }
    command_cfg = {
        "num_commands": 3,
        "lin_vel_x_range": [-0.5, 0.5],
        "lin_vel_y_range": [-0.5, 0.5],
        "ang_vel_range": [-math.pi, math.pi],
    }

    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="dodo-walking")
    parser.add_argument("-B", "--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=501)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    log_dir = f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name)

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    with open(f"{log_dir}/cfgs.pkl", "wb") as f:
        pickle.dump([env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg], f)

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=args.seed, performance_mode=True)

    env = DodoEnv(
        num_envs=args.num_envs, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg, command_cfg=command_cfg
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()

"""
# training
uv run dodo/dodo_train.py
"""
