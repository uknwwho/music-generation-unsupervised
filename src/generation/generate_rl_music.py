import os
import sys
import torch
import numpy as np
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from models.transformer import MusicTransformer
from generation.midi_export import matrix_to_midi


def generate_rl_samples():
    RL_MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "rl_tuned_transformer.pth")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "generated_midis")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading RL-Tuned Transformer model on {device}...")

    model = MusicTransformer().to(device)
    model.load_state_dict(torch.load(RL_MODEL_PATH))
    model.eval()

    num_samples = 10
    sequence_length = 300

    print(f"Composing {num_samples} RL-Optimized tracks using stochastic sampling...")

    for i in range(num_samples):
        # Seed with a random note
        current_seq = torch.zeros(1, 1, 128).to(device)
        current_seq[0, 0, np.random.randint(45, 75)] = 1.0

        with torch.no_grad():
            for step in tqdm(range(sequence_length), desc=f"RL Track {i + 1}/{num_samples}"):
                probabilities = model(current_seq)
                last_step_probs = probabilities[:, -1:, :]

                # --- THE FIX: Sampling instead of hard thresholding ---
                # This ensures if a note has a 20% chance, it still gets played 20% of the time.
                next_step = torch.bernoulli(last_step_probs)
                # ------------------------------------------------------

                current_seq = torch.cat((current_seq, next_step), dim=1)

        final_song_matrix = current_seq.squeeze(0).cpu().numpy()
        output_file = os.path.join(OUTPUT_DIR, f"RL_ALIGNED_composition_{i + 1}.mid")
        matrix_to_midi(final_song_matrix, output_file)

    print("\nSuccess!")


if __name__ == "__main__":
    generate_rl_samples()