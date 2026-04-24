import os
import numpy as np
from piano_roll import midi_to_piano_roll, segment_into_windows

# Dynamically find the project root regardless of where the script is run
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))

RAW_MIDI_DIR = os.path.join(PROJECT_ROOT, "data", "raw_midi")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


def process_dataset(max_files=1000):

    all_windows = []
    processed_count = 0

    print(f"Starting batch processing (Target: {max_files} files)...")

    for root, _, files in os.walk(RAW_MIDI_DIR):
        for file in files:
            if file.endswith(".mid"):
                if processed_count >= max_files:
                    break

                file_path = os.path.join(root, file)

                # 1. Convert to Piano Roll
                roll = midi_to_piano_roll(file_path)
                if roll is not None:
                    # 2. Segment into Windows
                    windows = segment_into_windows(roll)
                    if windows is not None:
                        all_windows.append(windows)
                        processed_count += 1

                        if processed_count % 100 == 0:
                            print(f"Processed {processed_count} files...")

        if processed_count >= max_files:
            break


    final_dataset = np.vstack(all_windows)


    save_path = os.path.join(PROCESSED_DIR, "training_data.npy")
    np.save(save_path, final_dataset)

    print("--- Preprocessing Complete! ---")
    print(f"Total Songs Processed: {processed_count}")
    print(f"Final Dataset Shape: {final_dataset.shape}")
    print(f"Saved to: {save_path}")


if __name__ == "__main__":
    process_dataset(max_files=1000)