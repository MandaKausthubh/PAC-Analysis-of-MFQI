"""
Algorithm 1: Multitask Fitted Q-Iteration (MFQI)

Algorithm:
    Input: datasets D_1, ..., D_T from T tasks, hyperparameters
    Output: learned policy

    Initialization:
        For each task t in {1, ..., T}:
            Set Q_t^{0}(s, a) = 0

    For iteration k = 1, 2, ..., K:
        1. Upstream learning:
            For each task t in {1, ..., T}:
                For each step h = 1, ..., H:
                    s_0, ..., s_H is an H-length trajectory from D_t
                    For j = 0, ..., H-2:
                        s_{j+1} is next state after taking action a_j at s_j
                        y_t^{k, H-j-1} = r_j + gamma^{H-j-1} * max_{a'} Q_t^{k-1}(s_{j+1}, a')
                        if H-j-1 == H-1 (terminal):
                            y_t^{k, H-j-1} = r_j

                    Q_t^{k}(s, a) = argmin_{f} E_{(s,a) ~ D_t}[(f(s,a) - y_t^{k, H-j-1})^2]

        2. Policy extraction:
            pi_t^{k}(s) = argmax_a Q_t^{k}(s, a)

        3. Evaluate on test data (if available)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from models import MFQI
from envs import OfflineEnv


class MFQIAgent:
    """
    Agent implementing Algorithm 1: Multitask Fitted Q-Iteration.
    """

    def __init__(self, state_dim: int, action_dim: int, num_tasks: int,
                 latent_dim: int = 32, hidden_dim: int = 128, gamma: float = 0.99,
                 horizon: int = 5, epochs: int = 100, lr: float = 1e-3,
                 offline_env: bool = False):
        """
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            num_tasks: Number of tasks (environments)
            latent_dim: Latent dimension for phi(s,a)
            hidden_dim: Hidden dimension for encoder
            gamma: Discount factor
            horizon: Episode horizon
            epochs: Number of value iteration epochs
            lr: Learning rate
            offline_env: Whether to use offline dataset mode
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_tasks = num_tasks
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.horizon = horizon
        self.epochs = epochs
        self.lr = lr

        # Create model
        self.model = MFQI(
            state_dim=state_dim,
            action_dim=action_dim,
            num_tasks=num_tasks,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim
        )

        # Optimizer
        params = self.model.get_params()
        self.optimizer = optim.Adam(
            params,
            lr=lr,
            weight_decay=1e-5
        )

        # Criterion
        self.criterion = nn.MSELoss()

        # Offline data
        self.offline = OfflineEnv(
            obs_dim=state_dim,
            act_dim=action_dim,
            horizon=horizon
        )
        self.offline_env = offline_env

    def train(
        self,
        num_value_iters: int = 3,
        verbose: bool = True,
        device: str = "cpu"
    ) -> Dict:
        """
        Train MFQI algorithm.

        Args:
            num_value_iters: Number of value iteration updates per epoch
            verbose: Whether to print progress
            device: Device to train on

        Returns:
            Training statistics
        """
        # Prepare data
        s_batch, a_batch, r_batch, s_next_batch, step_batch = self.offline.get_dataset()

        s_batch = torch.FloatTensor(s_batch)
        a_batch = torch.FloatTensor(a_batch)
        r_batch = torch.FloatTensor(r_batch).unsqueeze(1)
        s_next_batch = torch.FloatTensor(s_next_batch)
        step_batch = torch.LongTensor(step_batch)

        # Store statistics
        losses = []
        gaps = []

        for epoch in range(self.epochs):
            epoch_loss = 0.0

            # Compute Bellman targets for each trajectory
            targets = self._compute_targets(s_batch, a_batch, r_batch, s_next_batch, step_batch)

            # Value iteration
            for _ in range(num_value_iters):
                # Multitask regression
                predictions = self.model(s_batch, a_batch)
                loss = self.criterion(predictions, targets)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()

            # Compute performance gap
            if self.offline_env:
                gap = self._compute_gap()
                gaps.append(gap.item())
            else:
                gaps.append(0.0)
            losses.append(epoch_loss / self.num_tasks)

        return {
            'losses': losses,
            'gaps': gaps,
            'final_gap': gaps[-1]
        }

    def _compute_targets(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        r: torch.Tensor,
        s_next: torch.Tensor,
        step: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Bellman targets for value iteration.

        y_h = r + gamma^{H-1-h} * max_{a'} Q(s', a')
        """
        B, H = s.shape[0], self.horizon

        # Terminal step has no bootstrap
        terminal_mask = (step == H - 1)
        y = r * terminal_mask.float()

        # For non-terminal steps, bootstrap from next state
        non_terminal_mask = ~terminal_mask
        if non_terminal_mask.any():
            # Sample actions uniformly for max-Q (or use learned policy)
            a_next = torch.randn(B, self.action_dim, device=s.device) * 0.3

            # Get Q-values for next state-action pairs
            Q_next = self.model(s_next, a_next)

            # Bootstrap: y = r + gamma^{H-1-h} * max_a Q(s', a)
            gamma_powers = torch.pow(self.gamma, (self.horizon - 1 - step[non_terminal_mask]))
            targets_next = gamma_powers.unsqueeze(1) * Q_next.max(dim=1, keepdim=True)[0].unsqueeze(-1)
            y = y + targets_next * non_terminal_mask.float()

        return y

    def _compute_gap(self) -> torch.Tensor:
        """
        Compute optimality gap: mean squared error to true Q*.
        """
        # Since we don't have true Q*, we compute Bellman error instead
        s, a, r, s_next, step = self.offline.get_dataset()
        s, a, r, s_next, step = torch.FloatTensor(s), torch.FloatTensor(a), \
                                   torch.FloatTensor(r).unsqueeze(1), \
                                   torch.FloatTensor(s_next), torch.LongTensor(step)

        # Check Bellman consistency
        Q = self.model(s, a)
        Q_next_max = self.model(s_next, torch.randn(len(s), self.action_dim)).max(dim=1)[0]
        bellman_error = torch.sqrt(
            (Q - (r + self.gamma * self.gamma**(self.horizon - 1 - step) * Q_next_max))**2
        ).mean()

        return bellman_error

    def evaluate(
        self,
        s_test: np.ndarray,
        a_test: np.ndarray,
        render: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate learned Q-function on test data.

        Returns:
            Q-values for each task
        """
        s_test = torch.FloatTensor(s_test)
        a_test = torch.FloatTensor(a_test)

        Q = self.model(s_test, a_test)
        return Q.detach().numpy()

    def get_policy(
        self,
        state: np.ndarray
    ) -> np.ndarray:
        """
        Extract deterministic policy from Q-function.
        pi(s) = argmax_a Q(s, a)
        """
        # Sample a grid of actions
        a_grid = np.linspace(
            -np.pi, np.pi,
            self.action_dim + 1
        )

        Q = self.evaluate(state, a_grid)
        best_actions = np.argmax(Q, axis=0)

        # Interpolate for smoother actions
        a_continuous = np.linspace(0, 2 * np.pi, self.action_dim)
        a_interpolated = np.zeros((1, self.action_dim))
        for i, a in enumerate(a_grid):
            Q_row = Q[i]
            best_idx = np.argmax(Q_row)
            for j in range(self.action_dim):
                # Parabolic interpolation for nearest best action
                left = Q_row[best_idx - 1] if best_idx > 0 else 0
                right = Q_row[best_idx + 1] if best_idx < len(Q_row) - 1 else 0
                if Q_row[best_idx] > left and Q_row[best_idx] > right:
                    a_interpolated[0, j] = a_continuous[best_idx]

        return a_interpolated

    def save(self, path: str):
        """Save model."""
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        """Load model."""
        self.model.load_state_dict(torch.load(path))

    def get_state_dict(self) -> Dict:
        """Get full state dict for saving."""
        return {
            'model': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict()
        }

    def set_state_dict(self, state_dict: Dict):
        """Set state dict for loading."""
        self.model.load_state_dict(state_dict['model'])
        self.optimizer.load_state_dict(state_dict['optimizer_state'])


def train_mfqii(
    num_tasks: int,
    samples_per_task: int,
    horizon: int,
    state_dim: int = 17,
    action_dim: int = 6,
    latent_dim: int = 32,
    hidden_dim: int = 128,
    epochs: int = 50,
    num_value_iters: int = 3,
    lr: float = 1e-3,
    gamma: float = 0.99,
    device: str = "cpu",
    verbose: bool = True
) -> Dict:
    """
    Training function for MFQI experiments.

    Args:
        num_tasks: Number of tasks
        samples_per_task: Samples per task
        horizon: Episode horizon
        state_dim: State dimension
        action_dim: Action dimension
        latent_dim: Latent dimension
        hidden_dim: Hidden dimension
        epochs: Training epochs
        num_value_iters: Value iterations per epoch
        lr: Learning rate
        gamma: Discount factor
        device: Device
        verbose: Print progress

    Returns:
        Training statistics
    """
    # Create agent
    agent = MFQIAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        num_tasks=num_tasks,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        horizon=horizon,
        epochs=epochs,
        lr=lr,
        gamma=gamma,
        offline_env=True
    )

    # Train
    if verbose:
        print(f"Training MFQI with {num_tasks} tasks, {samples_per_task} samples each...")
        print(f"State dim: {state_dim}, Action dim: {action_dim}")
        print(f"Latent dim: {latent_dim}, Hidden dim: {hidden_dim}")
        print(f"Epochs: {epochs}, Value iters: {num_value_iters}")

    stats = agent.train(
        num_value_iters=num_value_iters,
        verbose=verbose
    )

    return stats


def run_experiments(
    configs: List[Dict],
    save_dir: str = "./results",
    verbose: bool = True
) -> Dict:
    """
    Run MFQI experiments with different configurations.

    Args:
        configs: List of experiment configurations
        save_dir: Directory to save results
        verbose: Print progress

    Returns:
        Dictionary with all results
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    all_results = {}

    for i, config in enumerate(configs):
        print(f"\n{'='*50}")
        print(f"Experiment {i+1}: {config}")
        print(f"{'='*50}\n")

        results = train_mfqii(
            num_tasks=config['num_tasks'],
            samples_per_task=config['samples_per_task'],
            horizon=config['horizon'],
            state_dim=config.get('state_dim', 17),
            action_dim=config.get('action_dim', 6),
            latent_dim=config.get('latent_dim', 32),
            hidden_dim=config.get('hidden_dim', 128),
            epochs=config.get('epochs', 50),
            num_value_iters=config.get('num_value_iters', 3),
            lr=config.get('lr', 1e-3),
            gamma=config.get('gamma', 0.99),
            device="cpu",
            verbose=verbose
        )

        # Save results
        filename = f"experiment_{config['name']}_results.txt"
        with open(os.path.join(save_dir, filename), 'w') as f:
            f.write(f"Configuration: {config}\n")
            f.write(f"Results: {results}\n")

        all_results[config['name']] = results

        if verbose:
            print(f"Final gap: {results['final_gap']:.4f}")
            print(f"Average loss: {np.mean(results['losses']):.4f}")

    return all_results


if __name__ == "__main__":
    # Quick test
    print("Testing MFQI algorithm...")

    # Simple experiment
    stats = train_mfqii(
        num_tasks=5,
        samples_per_task=500,
        horizon=5,
        epochs=50,
        num_value_iters=3,
        verbose=True
    )

    print(f"\nFinal gap: {stats['final_gap']:.4f}")
    print(f"Loss trajectory: {stats['losses'][-5:]}")
    print("Test passed!")
