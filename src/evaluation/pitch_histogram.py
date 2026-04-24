import pretty_midi
import numpy as np


def calculate_pitch_histogram(midi_path):
    """Calculates the distribution of the 12 pitch classes (C, C#, D, etc.)"""
    try:
        midi_data = pretty_midi.PrettyMIDI(midi_path)
        histogram = np.zeros(12)

        for instrument in midi_data.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    pitch_class = note.pitch % 12
                    histogram[pitch_class] += 1

        # Normalize the histogram
        if np.sum(histogram) > 0:
            histogram = histogram / np.sum(histogram)
        return histogram
    except Exception as e:
        print(f"Error reading {midi_path}: {e}")
        return np.zeros(12)