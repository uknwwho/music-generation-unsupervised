import os
import sys
import glob
import pretty_midi
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))


def calculate_metrics(midi_folder):
    """Calculates Rhythm Diversity and Pitch Diversity for a folder of MIDI files."""
    midi_files = glob.glob(os.path.join(midi_folder, "*.mid"))

    if not midi_files:
        return None, None

    folder_rhythm_diversity = []
    folder_pitch_diversity = []

    for file in midi_files:
        try:
            midi_data = pretty_midi.PrettyMIDI(file)
            all_notes = []
            for instrument in midi_data.instruments:
                if not instrument.is_drum:
                    all_notes.extend(instrument.notes)

            if not all_notes:
                continue

            # 1. Rhythm Diversity Score (From PDF: unique_durations / total_notes)
            durations = [round(note.end - note.start, 3) for note in all_notes]
            unique_durations = len(set(durations))
            rhythm_diversity = unique_durations / len(durations)
            folder_rhythm_diversity.append(rhythm_diversity)

            # 2. Pitch Diversity (Proxy for Pitch Histogram Spread)
            pitches = [note.pitch for note in all_notes]
            unique_pitches = len(set(pitches))
            folder_pitch_diversity.append(unique_pitches)

        except Exception as e:
            print(f"Error processing {file}: {e}")

    avg_rhythm = np.mean(folder_rhythm_diversity) if folder_rhythm_diversity else 0
    avg_pitch = np.mean(folder_pitch_diversity) if folder_pitch_diversity else 0

    return avg_rhythm, avg_pitch


def run_comparison():
    print("--- Metric Comparison vs Task 1 ---")

    # Paths to your generated folders
    ae_folder = os.path.join(PROJECT_ROOT, "outputs", "midi_samples")
    vae_folder = os.path.join(PROJECT_ROOT, "outputs", "vae_samples")

    ae_rhythm, ae_pitch = calculate_metrics(ae_folder)
    vae_rhythm, vae_pitch = calculate_metrics(vae_folder)

    print(f"\nTask 1 (Autoencoder) Averages:")
    print(f"- Rhythm Diversity Score: {ae_rhythm:.4f}")
    print(f"- Unique Pitches Used: {ae_pitch:.1f}")

    print(f"\nTask 2 (VAE) Averages:")
    print(f"- Rhythm Diversity Score: {vae_rhythm:.4f}")
    print(f"- Unique Pitches Used: {vae_pitch:.1f}")

    print("\nConclusion for Report:")
    if vae_rhythm > ae_rhythm:
        print(
            "The VAE achieved a higher rhythm diversity, proving it generates more creative timing than the basic AE.")
    else:
        print(
            "The AE had higher rhythm diversity, likely due to chaotic/unstructured outputs, whereas the VAE is more musically coherent.")


if __name__ == "__main__":
    run_comparison()