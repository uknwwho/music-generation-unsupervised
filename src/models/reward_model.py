import torch
import torch.nn as nn


class MusicScoringFunction:
    def __init__(self):
        """
        A heuristic Reward Function designed to mimic human preferences from the survey.
        Humans rated compositions higher when they had fewer repetitive single notes and fewer long silences.
        """
        pass

    def calculate_reward(self, generated_sequence):
        """
        Calculates a simulated human score [1.0 to 5.0] based on sequence characteristics.
        generated_sequence shape: (Seq_Len, 128)
        """
        # Ensure it's a float tensor
        seq = generated_sequence.float()

        # 1. Penalize extreme silence (if the model stops playing)
        total_notes_played = torch.sum(seq)
        if total_notes_played < 10:
            return 1.0  # Lowest human score

        # 2. Penalize single-key spamming (e.g., playing Middle C 400 times)
        # Sum along the time dimension to see how often each key was pressed
        key_frequencies = torch.sum(seq, dim=0)
        max_single_key_presses = torch.max(key_frequencies)

        # If a single key makes up more than 40% of the entire song, it's annoying spam.
        if max_single_key_presses > (total_notes_played * 0.4):
            return 2.0

            # 3. Reward Harmony & Pitch Diversity
        unique_pitches_used = torch.sum(key_frequencies > 0)

        if unique_pitches_used > 25:
            reward = 5.0
        elif unique_pitches_used > 15:
            reward = 4.5
        elif unique_pitches_used > 8:
            reward = 4.0
        else:
            reward = 3.0

        return float(reward)