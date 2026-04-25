import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple, Dict


@dataclass
class SyntheticMDP:
    S: int          # Number of states 
    A: int          # Number of actions
    H: int          # Horizon
    phi: np.ndarray   # State Action feature matrix
    w:   np.ndarray   # Target head
    P:   np.ndarray   # Transition probabilities
    R:   np.ndarray   # Reward vector
    Q_star: np.ndarray  # Optimal Q-values


def sa_index(s: int, a: int, A: int) -> int:
    return s * A + a


def build_stepwise_features(S: int, A: int, H: int, d: int, seed=0):
    rng = np.random.default_rng(seed)
    phi = np.zeros((H, S * A, d))

    for h in range(H):
        mat = rng.normal(size=(S * A, d))
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        phi[h] = mat

    return phi


def random_transition_kernel(S: int, A: int, H: int, seed=0):
    rng = np.random.default_rng(seed)
    P = np.zeros((H, S, A, S))

    for h in range(H):
        for s in range(S):
            for a in range(A):
                probs = rng.uniform(size=S)
                probs /= probs.sum()
                P[h, s, a] = probs

    return P


def build_Q_star(phi, w, S, A, H, T):
    Q = np.zeros((T, H, S, A))

    for t in range(T):
        for h in range(H):
            for s in range(S):
                for a in range(A):
                    Q[t, h, s, a] = (
                        phi[h, sa_index(s, a, A)] @ w[t, h]
                    )
    return Q


def recover_rewards(Q_star, P, S, A, H, T):
    R = np.zeros((T, H, S, A))

    for t in range(T):
        for h in range(H):
            for s in range(S):
                for a in range(A):
                    if h == H - 1:
                        R[t, h, s, a] = Q_star[t, h, s, a]
                    else:
                        next_val = np.sum(
                            P[h, s, a, :] *
                            np.max(Q_star[t, h + 1], axis=1)
                        )
                        R[t, h, s, a] = Q_star[t, h, s, a] - next_val
    return R




def build_multitask_mdp(S, A, H, d, T, seed=0):
    rng = np.random.default_rng(seed)

    phi = build_stepwise_features(S, A, H, d, seed)
    w = rng.normal(size=(T, H, d))
    P = random_transition_kernel(S, A, H, seed + 1)

    Q_star = build_Q_star(phi, w, S, A, H, T)
    R = recover_rewards(Q_star, P, S, A, H, T)

    return SyntheticMDP(S, A, H, phi, w, P, R, Q_star)


def generate_offline_data(
    mdp: SyntheticMDP,
    task: int,
    n_episodes: int,
    seed=0
):
    rng = np.random.default_rng(seed)
    data = []

    for _ in range(n_episodes):
        s = rng.integers(mdp.S)

        for h in range(mdp.H):
            a = rng.integers(mdp.A)
            s_next = rng.choice(mdp.S, p=mdp.P[h, s, a])
            r = mdp.R[task, h, s, a]

            data.append((h, s, a, r, s_next))
            s = s_next

    return data



def generate_fully_covered_data(mdp: SyntheticMDP, task: int, n_per_sa: int):
    data = []

    for h in range(mdp.H):
        for s in range(mdp.S):
            for a in range(mdp.A):
                for _ in range(n_per_sa):
                    s_next = np.random.choice(
                        mdp.S, p=mdp.P[h, s, a]
                    )
                    r = mdp.R[task, h, s, a]
                    data.append((h, s, a, r, s_next))

    return data











def multitask_fqi(mdp: SyntheticMDP, datasets: Dict[int, list]):
    T, H, d = mdp.w.shape
    S, A = mdp.S, mdp.A

    w_hat = np.zeros((T, H, d))

    for h in reversed(range(H)):
        for t in range(T):
            X, Y = [], []

            for (hh, s, a, r, s_next) in datasets[t]:
                if hh != h:
                    continue

                phi_sa = mdp.phi[h, sa_index(s, a, A)]

                if h == H - 1:
                    target = r
                else:
                    target = r + max(
                        mdp.phi[h + 1, sa_index(s_next, a2, A)]
                        @ w_hat[t, h + 1]
                        for a2 in range(A)
                    )

                X.append(phi_sa)
                Y.append(target)

            X = np.stack(X)
            Y = np.array(Y)

            w_hat[t, h] = np.linalg.lstsq(X, Y, rcond=None)[0]

    return w_hat



def evaluate_Q_error(mdp: SyntheticMDP, w_hat):
    T, H, S, A = mdp.Q_star.shape
    err = 0.0

    for t in range(T):
        for h in range(H):
            for s in range(S):
                for a in range(A):
                    q_hat = (
                        mdp.phi[h, sa_index(s, a, A)]
                        @ w_hat[t, h]
                    )
                    err += (q_hat - mdp.Q_star[t, h, s, a]) ** 2

    return err / (T * H * S * A)




S, A, H, d, T = 3, 2, 3, 2, 5

mdp = build_multitask_mdp(S, A, H, d, T, seed=42)

datasets = {
    t: generate_offline_data(mdp, t, n_episodes=300, seed=100 + t)
    for t in range(T)
}


# datasets = {
#     t: generate_fully_covered_data(mdp, t, n_per_sa=20)
#     for t in range(T)
# }
#

w_hat = multitask_fqi(mdp, datasets)

print("Mean Q-error:", evaluate_Q_error(mdp, w_hat))










