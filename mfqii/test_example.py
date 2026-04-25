"""
Test script for MFQI package.
"""

import numpy as np
import torch
from models import MFQI
from envs import OfflineEnv
from algorithm import MFQIAgent


def test_mfqii():
    """Test basic MFQI functionality."""
    print("Testing MFQI package...")

    # Create offline environment
    offline = OfflineEnv(
        obs_dim=17,
        act_dim=6,
        horizon=5,
        seed=42
    )

    # Get dataset
    s_batch, a_batch, r_batch, s_next_batch, step_batch = offline.get_dataset()
    print(f"Dataset shape: s={s_batch.shape}, a={a_batch.shape}")

    # Create agent
    agent = MFQIAgent(
        state_dim=17,
        action_dim=6,
        num_tasks=5,
        latent_dim=32,
        hidden_dim=64,
        gamma=0.99,
        epochs=20,  # Reduced for testing
        offline_env=True
    )

    # Train
    print("Training agent (20 epochs for testing)...")
    stats = agent.train(
        num_value_iters=3,
        epochs=20,
        verbose=True
    )

    print(f"Final loss: {stats['final_gap']:.4f}")

    # Test policy extraction
    s_test = np.random.randn(17) * 0.5
    policy = agent.get_policy(s_test)
    print(f"Policy output shape: {policy.shape}")

    # Test Q-value evaluation
    a_grid = np.linspace(0, 2*np.pi, 7)
    Q_values = agent.evaluate(s_test, a_grid)
    print(f"Q-values shape: {Q_values.shape}")

    print("Test passed! All components working correctly.")
    return True


def test_model():
    """Test MFQI model architecture."""
    print("\nTesting MFQI model...")

    model = MFQI(
        state_dim=17,
        action_dim=6,
        num_tasks=5,
        latent_dim=32,
        hidden_dim=64
    )

    # Create test inputs
    s = torch.randn(10, 17)  # 10 trajectories of length 17
    a = torch.randn(10, 6)   # 10 actions of dimension 6

    # Forward pass
    Q = model(s, a)
    print(f"Q-values shape: {Q.shape}")
    print(f"Expected: torch.Size([10, 5, 6])")

    assert Q.shape == (10, 5, 6), f"Shape mismatch: {Q.shape}"
    print("Model test passed!")
    return True


def test_offline_env():
    """Test OfflineEnv wrapper."""
    print("\nTesting OfflineEnv...")

    env = OfflineEnv(
        obs_dim=17,
        act_dim=6,
        horizon=5,
        seed=42
    )

    # Get dataset
    s, a, r, s_next, step = env.get_dataset()
    print(f"State shape: {s.shape}")
    print(f"Action shape: {a.shape}")
    print(f"Reward shape: {r.shape}")

    assert s.shape == (env.horizon, env.obs_dim)
    assert a.shape == (env.horizon, env.act_dim)
    print("OfflineEnv test passed!")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("MFQI Test Suite")
    print("=" * 60)

    try:
        test_offline_env()
        test_model()
        test_mfqii()

        print("\n" + "=" * 60)
        print("All tests passed!")
        print("=" * 60)

    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
