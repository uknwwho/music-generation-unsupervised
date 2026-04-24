import os
import sys
import torch
import numpy as np
import pretty_midi

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from models.autoencoder import LSTMAutoencoder


def matrix_to_midi(piano_roll, output_path, threshold=0.5):
    """Converts a neural network output matrix back into a listenable MIDI file."""
    midi = pretty_midi.PrettyMIDI()
    piano_program = pretty_midi.instrument_name_to_program('Acoustic Grand Piano')
    piano = pretty_midi.Instrument(program=piano_program)

    # Time step duration (adjust based on your original MIDI extraction settings, typically 0.1 to 0.125s)
    step_time = 0.125

    # Dictionary to keep track of notes that are currently being held down
    # Format: { pitch: start_time_step }
    active_notes = {}

    num_steps, num_pitches = piano_roll.shape

    for t in range(num_steps):
        for pitch in range(num_pitches):

            # Is the model saying this key should be pressed right now?
            is_active = piano_roll[t, pitch] > threshold

            # Scenario 1: A new note starts playing
            if is_active and pitch not in active_notes:
                active_notes[pitch] = t

            # Scenario 2: A note that was playing just stopped
            elif not is_active and pitch in active_notes:
                # Calculate the exact start and end times
                start_time = active_notes[pitch] * step_time
                end_time = t * step_time

                # Create ONE continuous note
                note = pretty_midi.Note(velocity=100, pitch=pitch, start=start_time, end=end_time)
                piano.notes.append(note)

                # Remove it from our active tracking
                del active_notes[pitch]

    # Scenario 3: Clean up any notes that were held until the very last second of the matrix
    for pitch, start_t in active_notes.items():
        start_time = start_t * step_time
        end_time = num_steps * step_time
        note = pretty_midi.Note(velocity=100, pitch=pitch, start=start_time, end=end_time)
        piano.notes.append(note)

    midi.instruments.append(piano)
    midi.write(output_path)


def generate_samples():
    TEST_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "train_test_split", "test.npy")
    MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "ae_model.pth")
    MIDI_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "midi_samples")

    os.makedirs(MIDI_OUTPUT_DIR, exist_ok=True)

    print("Loading model and test data...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize the model with the updated 512 hidden_dim
    model = LSTMAutoencoder().to(device)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()  # Set model to evaluation mode

    # Load test data and grab the first 5 sequences
    test_data = np.load(TEST_DATA_PATH)
    sample_inputs = torch.tensor(test_data[:5], dtype=torch.float32).to(device)

    print("Generating 5 reconstructed MIDI samples...")
    with torch.no_grad():
        reconstructions, _ = model(sample_inputs)

    # Convert back to CPU numpy arrays for processing
    reconstructions = reconstructions.cpu().numpy()

    for i in range(5):
        output_file = os.path.join(MIDI_OUTPUT_DIR, f"ae_sample_{i + 1}.mid")
        matrix_to_midi(reconstructions[i], output_file, threshold=0.5)
        print(f"Saved: {output_file}")

    print("\nTask 1 Deliverables Complete!")


if __name__ == "__main__":
    generate_samples()