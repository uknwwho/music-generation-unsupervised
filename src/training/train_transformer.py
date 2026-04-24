import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import math
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Path setup
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from models.transformer import MusicTransformer


def train_transformer():
    TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "train_test_split", "train.npy")
    MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "transformer_model.pth")
    PLOT_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "plots", "transformer_metrics.png")
    REPORT_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "perplexity_report.txt")

    print("Loading training data for Transformer...")
    train_data = np.load(TRAIN_DATA_PATH)
    tensor_data = torch.tensor(train_data, dtype=torch.float32)

    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Transformer on device: {device}")

    model = MusicTransformer().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    # We use Binary Cross Entropy because our model outputs sigmoid probabilities for 128 keys
    criterion = nn.BCELoss()

    epochs = 100
    loss_history = []
    ppl_history = []

    print("Starting Autoregressive Training Loop...")
    for epoch in range(epochs):
        epoch_loss = 0.0

        for batch in dataloader:
            x = batch[0].to(device)

            # 1. Autoregressive Shift
            # src: What the model sees (Timestep 0 to T-1)
            # tgt: What the model predicts (Timestep 1 to T)
            src = x[:, :-1, :]
            tgt = x[:, 1:, :]

            optimizer.zero_grad()

            # 2. Forward Pass (Causal mask is applied automatically inside the model)
            predictions = model(src)

            # 3. Calculate Loss
            loss = criterion(predictions, tgt)
            loss.backward()

            # 4. Gradient Clipping (Crucial for Transformers to prevent exploding gradients)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)

        # Calculate Perplexity: e^(Loss)
        perplexity = math.exp(avg_loss)

        loss_history.append(avg_loss)
        ppl_history.append(perplexity)

        print(f"Epoch [{epoch + 1}/{epochs}] - Loss: {avg_loss:.4f} | Perplexity: {perplexity:.4f}")

    # Save the model
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\nTransformer model saved to {MODEL_SAVE_PATH}")

    # --- Generate the Perplexity Evaluation Report Deliverable ---
    with open(REPORT_SAVE_PATH, "w") as f:
        f.write("--- Transformer Perplexity Evaluation Report ---\n")
        f.write(f"Final Training Loss: {loss_history[-1]:.4f}\n")
        f.write(f"Final Perplexity: {ppl_history[-1]:.4f}\n\n")
        f.write("Interpretation:\n")
        f.write(
            "Perplexity measures how 'surprised' or 'confused' the model is when predicting the next musical note.\n")
        f.write(
            "A score closer to 1.0 indicates that the Transformer has successfully learned the structural rules of the music dataset and is highly confident in its autoregressive predictions.\n")
    print(f"Perplexity report saved to {REPORT_SAVE_PATH}")

    # Plot Loss and Perplexity on the same graph
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = 'tab:red'
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('BCE Loss', color=color)
    ax1.plot(range(1, epochs + 1), loss_history, color=color, label='Loss')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Perplexity', color=color)
    ax2.plot(range(1, epochs + 1), ppl_history, color=color, linestyle='dashed', label='Perplexity')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    plt.title('Task 3: Autoregressive Transformer Training Metrics')
    plt.savefig(PLOT_SAVE_PATH)
    print(f"Metrics curve saved to {PLOT_SAVE_PATH}")


if __name__ == "__main__":
    train_transformer()