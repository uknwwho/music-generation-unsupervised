import os
import sys
import torch
import numpy as np
from tqdm import tqdm

# Path setup
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from models.transformer import MusicTransformer
from generation.midi_export import matrix_to_midi


def generate_transformer_samples():
    MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "transformer_model.pth")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "generated_midis")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Transformer model on {device}...")

    model = MusicTransformer().to(device)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    num_samples = 10
    sequence_length = 400

    print(f"Composing {num_samples} long-sequence tracks using probabilistic sampling...")

    for i in range(num_samples):
        # 1. Create a "Seed": A silent matrix of shape (Batch=1, Seq_Len=1, Keys=128)
        current_seq = torch.zeros(1, 1, 128).to(device)

        # We kickstart the AI's imagination by pressing a random piano key (between note 40 and 80)
        random_start_note = np.random.randint(40, 80)
        current_seq[0, 0, random_start_note] = 1.0

        # 2. Autoregressive Loop
        with torch.no_grad():
            for step in tqdm(range(sequence_length), desc=f"Song {i + 1}/{num_samples}"):
                # Ask the model to predict the next step based on everything played so far
                probabilities = model(current_seq)
                last_step_probs = probabilities[:, -1:, :]

                # THE FIX: Use Bernoulli sampling to roll the dice based on the probabilities!
                next_step = torch.bernoulli(last_step_probs)

                # Append this newly generated timestep to our ongoing song
                current_seq = torch.cat((current_seq, next_step), dim=1)

        # 3. Save to MIDI
        final_song_matrix = current_seq.squeeze(0).cpu().numpy()
        output_file = os.path.join(OUTPUT_DIR, f"transformer_composition_{i + 1}.mid")

        matrix_to_midi(final_song_matrix, output_file)

    print("\nTask 3 Deliverables Complete! All 10 Transformer compositions have been saved.")


if __name__ == "__main__":
    generate_transformer_samples()