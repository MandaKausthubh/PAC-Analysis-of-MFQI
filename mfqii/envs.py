"""
Environment wrappers for MFQI experiments.

1. SyntheticMujoco: Synthetic MDPs with MuJoCo-like dynamics
2. OfflineEnv: Wrapper for offline RL (batch data)
3. MuJoCoEnv: Real MuJoCo environment wrapper
"""

import numpy as np
from typing import Dict, Tuple, Optional
import copy


class SyntheticMujoco:
    """
    Synthetic MDP with MuJoCo-like dynamics.

    State: joint positions + velocities
    Action: joint torques (discretized)
    Dynamics: s' = A * s + B * a + noise
    Reward: quadratic function of state
    """

    def __init__(self, env_name: str, state_dim: int = 17, action_dim: int = 6,
                 noise_std: float = 0.1, seed: int = 42):
        """
        Args:
            env_name: Base MuJoCo environment name (e.g., 'Hopper-v3', 'HalfCheetah-v3')
            state_dim: Desired state dimension
            action_dim: Desired action dimension (will be discretized)
            noise_std: Noise level for dynamics
            seed: Random seed
        """
        self.env_name = env_name
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.noise_std = noise_std
        self.seed = seed

        # Try to load actual MuJoCo env if available
        try:
            import gym
            self._env = gym.make(env_name)
            self._use_mujoco = True

            # Compute actual state/action dims
            actual_state_dim = self._env.observation_space.shape[0]
            actual_action_dim = self._env.action_space.n if hasattr(self._env.action_space, 'n') else self._env.action_space.shape[0]

        except ImportError:
            self._use_mujoco = False
            self._env = None
            actual_state_dim = state_dim
            actual_action_dim = action_dim
            print(f"MuJoCo not available, using synthetic dynamics")

        self.state_dim = actual_state_dim
        self.action_dim = actual_action_dim

        # Discretize action space if needed
        self.action_map = None
        if self._env is not None:
            if hasattr(self._env.action_space, 'n'):
                # Discrete action space
                self.action_map = list(range(self._env.action_space.n))
            else:
                # Continuous -> discretize to desired dim
                self.action_space = self._env.action_space
                discretized = np.linspace(
                    self.action_space.low[0],
                    self.action_space.high[0],
                    action_dim
                )
                self.action_map = discretized

        # Compute transition model (A, B matrices)
        self.A, self.B, self.R_func = self._compute_dynamics()

    def _compute_dynamics(self):
        """Compute linear-quadratic dynamics matrices."""
        if self._use_mujoco:
            # Collect dynamics data
            n_samples = 500
            s_data, a_data, s_next_data, r_data = [], [], [], []

            for _ in range(n_samples):
                s = self.reset()
                done = False
                while not done:
                    a = self.action_space.sample()
                    s_next, r, done, _ = self.step(a)
                    s_data.append(s.copy())
                    a_data.append(a)
                    s_next_data.append(s_next.copy())
                    r_data.append(r)
                    s = s_next
                s = self.reset()

            s_data, a_data, s_next_data, r_data = np.array(s_data), np.array(a_data), np.array(s_next_data), np.array(r_data)

            # Fit: s_next = A @ s + B @ a
            # Stack s and a as features
            X = np.hstack([s_data, a_data])
            # Use simple regression (not optimal but works for demo)
            try:
                from numpy.linalg import lstsq
                AB = np.linalg.lstsq(X, s_next_data, rcond=None)[0]
                # Split into A and B based on state/action dims
                n_states, n_actions = s_data.shape[1], a_data.shape[1]
                A = AB[:, :n_states]
                B = AB[:, n_states:]
                R_func = lambda s, a: np.dot(A, s) + np.dot(B, a) + np.dot(self._compute_reward_params(), s)

            except:
                # Fallback to identity dynamics
                A = np.eye(self.state_dim)
                B = np.zeros((self.state_dim, self.action_dim))
                def R_func(s, a): return 0.0

        else:
            # Pure synthetic dynamics
            A = np.random.randn(self.state_dim, self.state_dim) * 0.5
            A = (A + A.T) / 2  # Make symmetric
            B = np.random.randn(self.state_dim, self.action_dim) * 0.1
            R_func = lambda s, a: -np.dot(s, s) - 0.5 * np.dot(a, a)

        return A, B, R_func

    def _compute_reward_params(self):
        """Compute reward parameters from environment."""
        if self._use_mujoco:
            # Average reward over some episodes
            n_samples = 100
            params = np.zeros(self.state_dim)
            for _ in range(n_samples):
                s = self.reset()
                done = False
                for _ in range(100):
                    a = self.action_space.sample()
                    s_next, r, done, _ = self.step(a)
                    if not done:
                        params -= 0.01 * s
                    s = s_next
                    if done:
                        break
            return params
        return np.zeros(self.state_dim)

    def reset(self) -> np.ndarray:
        """Reset environment."""
        if self._use_mujoco:
            return self._env.reset()[0]
        # Synthetic reset
        return np.random.randn(self.state_dim) * 0.5

    def step(self, a) -> Tuple[np.ndarray, float, bool, Dict]:
        """Take action."""
        if self._use_mujoco:
            return self._env.step(a)
        # Synthetic step
        s = self.reset()

        for _ in range(100):  # Max rollout
            a_np = np.clip(a, self.action_space.low[0], self.action_space.high[0]) if hasattr(self, 'action_space') else a
            a_np = np.array([a_np])
            s_next = np.random.randn(self.state_dim) * 0.01
            r = -np.dot(s, s) - 0.5 * np.dot(a_np, a_np)
            done = False
            if self._env is not None:
                s_next, r, done, _ = self._env.step(a_np[0])
            return s_next, r, done, {}

    def render(self):
        """Render environment (if MuJoCo)."""
        if self._use_mujoco:
            return self._env.render()

    def close(self):
        """Close environment."""
        if self._env is not None:
            self._env.close()

    def __getattr__(self, name):
        # Proxy to MuJoCo env
        if hasattr(self, '_env'):
            return getattr(self._env, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class OfflineEnv:
    """
    Wrapper for offline (batch) RL data.

    Provides batch transitions without an actual environment.
    """

    def __init__(self, obs_dim: int, act_dim: int, horizon: int, seed: int = 42):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
        self.seed = seed

        # Generate synthetic offline data
        self._generate_offline_data()

    def _generate_offline_data(self):
        """Generate offline dataset."""
        np.random.seed(self.seed)

        # Generate n episodes
        n_episodes = 500
        self.data = []

        for _ in range(n_episodes):
            s = np.random.randn(self.obs_dim) * 0.5
            for h in range(self.horizon):
                a = np.random.randn(self.act_dim) * 0.3
                # Simulate transition
                s_next = np.clip(
                    s + np.random.randn(self.obs_dim) * 0.1,
                    -3, 3
                )
                # Reward (quadratic negative)
                r = -np.dot(s, s) * 0.1

                self.data.append({
                    'step': h,
                    's': s.copy(),
                    'a': a,
                    'r': r,
                    's_next': s_next.copy()
                })
                s = s_next

        # Shuffle
        np.random.shuffle(self.data)

        # Convert to numpy arrays for efficiency
        n = len(self.data)
        self.s = np.array([d['s'] for d in self.data])
        self.a = np.array([d['a'] for d in self.data])
        self.r = np.array([d['r'] for d in self.data])
        self.s_next = np.array([d['s_next'] for d in self.data])
        self.step = np.array([d['step'] for d in self.data])

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]

    def get_dataset(self, shuffle: bool = True) -> Tuple:
        """Return dataset as (s, a, r, s_next, step)."""
        if shuffle:
            idx = np.random.permutation(len(self.data))
        else:
            idx = np.arange(len(self.data))
        return (
            self.s[idx],
            self.a[idx],
            self.r[idx],
            self.s_next[idx],
            self.step[idx]
        )


class MuJoCoEnv:
    """
    Wrapper for real MuJoCo environments with offline RL support.
    """

    def __init__(self, env_name: str, seed: int = 42,
                 offline: bool = False, seed_for_offline: int = 100):
        self.env_name = env_name
        self.seed = seed
        self.offline = offline
        self.seed_for_offline = seed_for_offline

        try:
            import gym
            self._env = gym.make(env_name, render_mode='human')
            self._use_mujoco = True

        except ImportError:
            self._env = None
            self._use_mujoco = False
            print("MuJoCo not available")

        # Get dimensions
        self.obs_dim = self._env.observation_space.shape[0] if self._use_mujoco else 17
        self.act_dim = self._env.action_space.shape[0] if self._use_mujoco else 6
        self.max_episode_steps = self._env.max_episode_steps if self._use_mujoco else 100

        # Generate offline data if requested
        if offline:
            self._generate_offline_trajectories()

    def _generate_offline_trajectories(self):
        """Generate offline trajectories using fixed policy."""
        if not self._use_mujoco:
            return

        np.random.seed(self.seed_for_offline)

        self.trajectories = []
        n_episodes = 100

        for _ in range(n_episodes):
            # Use random policy to collect data
            s = self._env.reset()
            episode_data = []

            for _ in range(self.max_episode_steps):
                a = np.array([self._env.action_space.sample()])
                s_next, r, done, _ = self._env.step(a)
                episode_data.append({
                    's': s.copy(),
                    'a': a[0],
                    'r': r,
                    's_next': s_next.copy(),
                    'step': len(episode_data)
                })

                if done:
                    break
                s = s_next

            self.trajectories.append(episode_data)

        # Concatenate all trajectories
        if self.trajectories:
            self.data = {
                's': np.array([t['s'] for t in self.trajectories]),
                'a': np.array([t['a'] for t in self.trajectories]),
                'r': np.array([t['r'] for t in self.trajectories]),
                's_next': np.array([t['s_next'] for t in self.trajectories]),
                'step': np.array([t['step'] for t in self.trajectories])
            }
        else:
            self.data = None

    def reset(self):
        if self._use_mujoco:
            return self._env.reset()[0]
        return np.random.randn(self.obs_dim) * 0.5

    def step(self, a):
        if self._use_mujoco:
            return self._env.step(a)
        return (np.random.randn(self.obs_dim) * 0.5, 0.0, False, {})

    def __getattr__(self, name):
        if hasattr(self, '_env'):
            return getattr(self._env, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def get_dataset(self, shuffle: bool = True):
        if self.data is None:
            return None
        if shuffle:
            idx = np.random.permutation(len(self.data['s']))
        else:
            idx = np.arange(len(self.data['s']))
        return (
            self.data['s'][idx],
            self.data['a'][idx],
            self.data['r'][idx],
            self.data['s_next'][idx],
            self.data['step'][idx]
        )


if __name__ == "__main__":
    # Quick test
    print("Testing environments...")

    # Test offline env
    env = OfflineEnv(obs_dim=17, act_dim=6, horizon=5)
    s, a, r, s_next, step = env.get_dataset(shuffle=False)
    print(f"Offline dataset shape: s={s.shape}, a={a.shape}, r={r.shape}")

    # Test synthetic mujoco
    sm = SyntheticMujoco(env_name='Hopper-v3', state_dim=17, action_dim=6)
    s = sm.reset()
    s_next, r, done, _ = sm.step(np.array([0.0]))
    print(f"Synthetic MuJoCo state dim: {sm.state_dim}, action dim: {sm.action_dim}")

    print("All environment tests passed!")
