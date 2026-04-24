import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Tell Matplotlib to run in headless mode to prevent GUI crashes
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from models.autoencoder import LSTMAutoencoder


def train_autoencoder():
    TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "train_test_split", "train.npy")
    MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "ae_model.pth")
    PLOT_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "plots", "ae_loss.png")

    print("Loading training data...")
    train_data = np.load(TRAIN_DATA_PATH)
    tensor_data = torch.tensor(train_data, dtype=torch.float32)

    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # NOTE: Ensure hidden_dim is updated to 512 in autoencoder.py as well!
    model = LSTMAutoencoder().to(device)

    # LOWERED LEARNING RATE: 0.0005 instead of 0.001
    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    # INCREASED EPOCHS
    epochs = 150
    loss_history = []

    # BALANCED POSITIONAL WEIGHT
    pos_weight = 10.0
    epsilon = 1e-8

    print("Starting Training Loop with Optimized Hyperparameters...")
    for epoch in range(epochs):
        epoch_loss = 0.0

        for batch in dataloader:
            x = batch[0].to(device)
            optimizer.zero_grad()

            x_hat, _ = model(x)

            loss = -torch.mean(
                pos_weight * x * torch.log(x_hat + epsilon) +
                (1 - x) * torch.log(1 - x_hat + epsilon)
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"Epoch [{epoch + 1}/{epochs}] - Weighted Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), loss_history, marker='o', color='g', label='Optimized Loss')
    plt.title('Task 1: Autoencoder Reconstruction Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOT_SAVE_PATH)
    print(f"Loss curve saved to {PLOT_SAVE_PATH}")


if __name__ == "__main__":
    train_autoencoder()