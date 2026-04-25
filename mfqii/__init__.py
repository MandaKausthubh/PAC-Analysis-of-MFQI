"""
MFQI (Multitask Fitted Q-Iteration) Package

A PyTorch implementation of MFQI for multitask offline RL.

Algorithms:
- Algorithm 1: Multitask Fitted Q-Iteration with shared encoder
- Single-task FQI (for comparison)

Environments:
- SyntheticMujoco: Synthetic MDPs with MuJoCo-like dynamics
- OfflineEnv: Batch data wrapper
- MuJoCoEnv: Real MuJoCo environment wrapper

Usage:
    from mfqii import MFQIAgent, SyntheticMujoco, OfflineEnv

    # Create agent
    agent = MFQIAgent(state_dim=17, action_dim=6, num_tasks=5)

    # Train
    stats = agent.train(num_value_iters=3, epochs=50)

    # Evaluate
    Q_values = agent.evaluate(test_states, test_actions)
"""

from models import MFQI, SharedEncoder, TaskHead, SingleTaskFQI
from envs import SyntheticMujoco, OfflineEnv, MuJoCoEnv
from algorithm import MFQIAgent, train_mfqii, run_experiments

__version__ = "0.1.0"
__author__ = "Your Name"

__all__ = [
    # Models
    'MFQI',
    'SharedEncoder',
    'TaskHead',
    'SingleTaskFQI',
    # Environments
    'SyntheticMujoco',
    'OfflineEnv',
    'MuJoCoEnv',
    # Algorithm
    'MFQIAgent',
    'train_mfqii',
    'run_experiments'
]
