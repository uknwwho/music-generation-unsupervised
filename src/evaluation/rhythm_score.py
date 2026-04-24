import pretty_midi


def calculate_rhythm_diversity(midi_path):
    """Calculates Rhythm Diversity Score: unique_durations / total_notes"""
    try:
        midi_data = pretty_midi.PrettyMIDI(midi_path)
        all_notes = []
        for instrument in midi_data.instruments:
            if not instrument.is_drum:
                all_notes.extend(instrument.notes)

        if not all_notes:
            return 0.0

        durations = [round(note.end - note.start, 3) for note in all_notes]
        unique_durations = len(set(durations))
        return unique_durations / len(durations)
    except Exception as e:
        print(f"Error reading {midi_path}: {e}")
        return 0.0