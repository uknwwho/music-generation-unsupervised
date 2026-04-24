import pretty_midi
import numpy as np


def midi_to_piano_roll(midi_path, fs=8):

    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        piano_roll = pm.get_piano_roll(fs=fs)
        piano_roll = piano_roll.T
        piano_roll[piano_roll > 0] = 1
        return piano_roll
    except Exception:
        return None


def segment_into_windows(piano_roll, window_size=64):

    num_windows = piano_roll.shape[0] // window_size
    if num_windows == 0:
        return None

    truncated_roll = piano_roll[:num_windows * window_size]
    segmented_data = truncated_roll.reshape(num_windows, window_size, 128)
    return segmented_data