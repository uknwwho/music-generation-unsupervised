import os
import sys
import torch
import numpy as np

# This points to the 'src' directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(SRC_DIR)

# Now it will find models.vae correctly
from models.vae import LSTMVae
from generation.midi_export import matrix_to_midi


def generate_8_samples():
    # Make sure we use the same pathing for the model and output
    PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
    MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "vae_model.pth")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "vae_samples")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize with 512 hidden_dim to match your training
    model = LSTMVae(hidden_dim=512).to(device)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    print(f"Generating 8 original samples from VAE latent space using {device}...")

    with torch.no_grad():
        # latent_dim is 64 based on your model file
        z = torch.randn(8, 64).to(device)

        # Decoding process
        z_repeated = z.unsqueeze(1).repeat(1, 64, 1)
        dec_in = torch.relu(model.decoder_fc(z_repeated))

        # 1. Get the 512-dimensional abstract sequence from the LSTM
        dec_out, _ = model.decoder_lstm(dec_in)

        # 2. Translate the 512 dimensions down to the 128 standard piano keys
        logits = model.decoder_out(dec_out)

        # 3. Convert to probabilities
        samples = torch.sigmoid(logits).cpu().numpy()

    for i in range(8):
        output_file = os.path.join(OUTPUT_DIR, f"vae_generated_{i + 1}.mid")
        matrix_to_midi(samples[i], output_file)
        print(f"Saved: {output_file}")


if __name__ == "__main__":
    generate_8_samples()