import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from models.vae import LSTMVae


def vae_loss_function(recon_x, x, mu, logvar, pos_weight=5.0, beta=1.0):
    """
    Combined Loss: Weighted Reconstruction Loss + Scaled KL Divergence (beta)
    """
    epsilon = 1e-8
    recon_loss = -torch.mean(
        pos_weight * x * torch.log(recon_x + epsilon) +
        (1 - x) * torch.log(1 - recon_x + epsilon)
    )

    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss /= x.size(0) * x.size(1) * x.size(2)

    # Multiply KL loss by beta for annealing
    return recon_loss + (beta * kl_loss), recon_loss, kl_loss


def train_vae():
    TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "train_test_split", "train.npy")
    MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "vae_model.pth")
    PLOT_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "plots", "vae_loss.png")

    print("Loading training data for VAE...")
    train_data = np.load(TRAIN_DATA_PATH)
    tensor_data = torch.tensor(train_data, dtype=torch.float32)

    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training VAE on device: {device}")

    model = LSTMVae(hidden_dim=512).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    epochs = 150
    history = {'total': [], 'recon': [], 'kl': []}

    print("Starting VAE Training Loop with KL Annealing...")
    for epoch in range(epochs):
        train_loss = 0
        train_recon = 0
        train_kl = 0

        # KL Annealing: linearly increase beta from 0 to 1 over the first 50 epochs
        beta = min(1.0, epoch / 50.0)

        for batch in dataloader:
            x = batch[0].to(device)
            optimizer.zero_grad()

            recon_x, mu, logvar = model(x)

            # Use pos_weight=5.0 as the sweet spot, and pass in the current beta
            loss, recon, kl = vae_loss_function(recon_x, x, mu, logvar, pos_weight=5.0, beta=beta)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_recon += recon.item()
            train_kl += kl.item()

        avg_loss = train_loss / len(dataloader)
        history['total'].append(avg_loss)
        history['recon'].append(train_recon / len(dataloader))
        history['kl'].append(train_kl / len(dataloader))

        print(
            f"Epoch [{epoch + 1}/{epochs}] - Beta: {beta:.2f} | Total: {avg_loss:.4f} (Recon: {history['recon'][-1]:.4f}, KL: {history['kl'][-1]:.4f})")

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"VAE Model saved to {MODEL_SAVE_PATH}")

    plt.figure(figsize=(10, 6))
    plt.plot(history['total'], label='Total Loss')
    plt.plot(history['recon'], label='Recon Loss')
    plt.plot(history['kl'], label='KL Loss')
    plt.title('Task 2: VAE Training Loss with Annealing')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOT_SAVE_PATH)


if __name__ == "__main__":
    train_vae()