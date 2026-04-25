import torch
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Set Device (MPS for Mac, CUDA for NVIDIA, or CPU) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# --- 2. Model Architecture (Shared Encoder + Multi-Task Heads) ---
class MQRLNetwork(nn.Module):
    def __init__(self, input_dim, d_latent, num_tasks):
        super(MQRLNetwork, self).__init__()
        # The 'Bottleneck' representation
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, d_latent)
        ).to(device)
        
        # Linear heads (Assumption 3.1)
        self.decoders = nn.ModuleList([
            nn.Linear(d_latent, 1, bias=False).to(device) for _ in range(num_tasks)
        ])

    def forward(self, x, task_id):
        phi = self.encoder(x)
        # Normalize features as per low-rank theory
        phi = torch.nn.functional.normalize(phi, p=2, dim=1)
        return self.decoders[task_id](phi)

# --- 3. Synthetic Data Generator (Supports Non-Realizability) ---
def generate_data(n, T, input_dim, d_model, realizable=True):
    # If not realizable, the environment uses a much higher rank than the model
    d_true = d_model if realizable else 100 
    
    true_phi_weight = torch.randn(input_dim, d_true, device=device)
    data = []
    
    for t in range(T):
        w_star = torch.randn(d_true, 1, device=device)
        s = torch.randn(n, input_dim, device=device)
        
        # Ground Truth Q* calculation
        phi_star = torch.nn.functional.normalize(s @ true_phi_weight, p=2, dim=1)
        q_star = phi_star @ w_star
        
        # BREAK REALIZABILITY: Add a non-linear bias the model cannot represent
        if not realizable:
            # Adding a high-frequency sine component based on state
            q_star += 0.8 * torch.sin(s[:, 0:1] * 10.0) 
            
        # Add small observation noise (Statistical Noise)
        rewards = q_star + torch.randn(n, 1, device=device) * 0.05
        data.append({'s': s, 'r': rewards, 'q_star': q_star})
        
    return data

# --- 4. Training Logic ---
def run_training_session(n, T, realizable):
    input_dim = 20
    d_latent = 10 # Model Rank
    epochs = 200
    
    data = generate_data(n, T, input_dim, d_latent, realizable)
    model = MQRLNetwork(input_dim, d_latent, T).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.MSELoss()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = 0
        for t in range(T):
            pred = model(data[t]['s'], t)
            loss += criterion(pred, data[t]['r'])
        loss.backward()
        optimizer.step()
        
    # Evaluate Final Optimality Gap
    final_gap = 0
    with torch.no_grad():
        for t in range(T):
            pred = model(data[t]['s'], t)
            final_gap += torch.mean((pred - data[t]['q_star'])**2).item()
    return final_gap / T

# --- 5. Experiment: Scaling n with and without Realizability ---
ns = list(range(10, 1001, 1))
print("Starting Experiments...")

tqdm_ns = tqdm(ns)
T_fixed = 20
results_real = []
results_non_real = []
for n in tqdm_ns:
    tqdm_ns.set_description(f"n={n}")
    results_real.append(run_training_session(n, T_fixed, realizable=True))
    results_non_real.append(run_training_session(n, T_fixed, realizable=False))

# --- 6. Plotting the results ---
plt.figure(figsize=(10, 6))

# Realizable Case (Should look like 1/n)
plt.plot(ns, results_real, 'o-', color='blue', label='Realizable (Statistical Error only)')

# Non-Realizable Case (Should plateau)
plt.plot(ns, results_non_real, 's-', color='red', label='Non-Realizable (Approx + Stat Error)')

# Draw the 'Approximation Error' Floor
plt.axhline(y=min(results_non_real)*0.9, color='gray', linestyle='--', label='Approx. Error Floor ($\mathcal{E}_{Approx}$)')

# plt.xscale('log')
# plt.yscale('log')
plt.title("MQRL Generalization: The Impact of Approximation Error", fontsize=14)
plt.xlabel("Samples per Task (n) - Log Scale", fontsize=12)
plt.ylabel("Optimality Gap (MSE to $Q^*$) - Log Scale", fontsize=12)
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend()
plt.show()
