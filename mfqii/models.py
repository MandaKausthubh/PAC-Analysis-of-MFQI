"""
Model architectures for MFQI (Multitask Fitted Q-Iteration)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedEncoder(nn.Module):
    """
    Shared encoder for state-action features across tasks.

    phi_theta(s, a) in R^d
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128, latent_dim=32, norm=True):
        super().__init__()
        self.norm = norm
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU()
        )

    def forward(self, s, a):
        x = torch.cat([s, a], dim=-1)
        z = self.net(x)
        if self.norm:
            z = F.normalize(z, p=2, dim=-1)
        return z


class TaskHead(nn.Module):
    """
    Task-specific Q-function head.
    Q_t(s,a) = <phi_theta(s,a), w_t>
    """
    def __init__(self, latent_dim):
        super().__init__()
        self.linear = nn.Linear(latent_dim, 1, bias=False)

    def forward(self, z):
        return self.linear(z)


class MFQI(nn.Module):
    """
    Multitask Fitted Q-Iteration with shared encoder.

    Model architecture:
        - Shared encoder: phi_theta(s,a) in R^d
        - Task-specific heads: Q_t(s,a) = <phi_theta(s,a), w_t>

    Training:
        For each iteration (k):
        1. Compute Bellman targets: y_t = r + gamma * max_{a'} Q_t(s', a')
        2. Multitask regression: min_{theta, {w_t}} 1/(nT) sum_{t=1}^T sum_{i=1}^n (Q_t(s_i, a_i) - y_i)^2
    """
    def __init__(self, state_dim, action_dim, num_tasks, latent_dim=32,
                 hidden_dim=128, norm=True):
        super().__init__()
        self.encoder = SharedEncoder(state_dim, action_dim, hidden_dim=hidden_dim,
                                      latent_dim=latent_dim, norm=norm)
        self.heads = nn.ModuleList([
            TaskHead(latent_dim) for _ in range(num_tasks)
        ])
        self.latent_dim = latent_dim
        self.num_tasks = num_tasks

    def forward(self, s, a, task_id):
        """Compute Q-value for a specific task."""
        z = self.encoder(s, a)
        return self.heads[task_id](z)

    def forward_all(self, s, a, task_ids=None):
        """
        Compute Q-values for all tasks.

        Args:
            s: states (B, state_dim)
            a: actions (B, action_dim)
            task_ids: task IDs (B,) if provided, otherwise returns all tasks (num_tasks,)

        Returns:
            Q-values (B, num_tasks) or (B, 1) for single task
        """
        z = self.encoder(s, a)
        if task_ids is None:
            # Return all tasks
            Q = torch.stack([head(z) for head in self.heads], dim=1)
            return Q
        else:
            # Return selected tasks
            Q = torch.stack([self.heads[tid](z) for tid in task_ids], dim=1)
            return Q

    def get_params(self):
        """Get parameters for optimization."""
        params = [
            {'params': self.encoder.parameters(), 'lr': 1e-3},
            {'params': [p for head in self.heads for p in head.parameters()],
             'lr': 1e-3}
        ]
        return params


class SingleTaskFQI(nn.Module):
    """
    Single-task Fitted Q-Iteration for comparison (no sharing).
    """
    def __init__(self, state_dim, action_dim, horizon, hidden_dim=128, latent_dim=32):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim)
            ) for _ in range(horizon)
        ])

    def forward(self, s, a, stage):
        return self.stages[stage](s, a)

    def forward_all(self, s, a):
        return torch.stack([self.stages[i](s, a) for i in range(len(self.stages))], dim=1)


class TargetModel(nn.Module):
    """
    Target model for double-update stability (optional).
    """
    def __init__(self, model):
        super().__init__()
        # Copy weights from model
        for name, param in model.named_parameters():
            setattr(self, name, param.clone().requires_grad_(False))

    def load_state_dict(self, state_dict):
        self.load_state_dict(state_dict)


if __name__ == "__main__":
    # Quick test
    model = MFQI(state_dim=10, action_dim=5, num_tasks=5, latent_dim=32)

    s = torch.randn(4, 10)
    a = torch.randn(4, 5)

    q_single = model(s, a, task_id=0)
    q_multi = model(s, a, task_ids=[0, 1])
    q_all = model(s, a)

    print(f"Single task Q-shape: {q_single.shape}")
    print(f"Selected tasks Q-shape: {q_multi.shape}")
    print(f"All tasks Q-shape: {q_all.shape}")
    print("Model test passed!")
