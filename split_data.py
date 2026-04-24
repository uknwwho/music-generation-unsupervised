import os
import numpy as np

# Paths
PROCESSED_DIR = os.path.abspath("data/processed")
SPLIT_DIR = os.path.abspath("data/train_test_split")

# Load the full dataset
data_path = os.path.join(PROCESSED_DIR, "training_data.npy")
print("Loading data...")
data = np.load(data_path)

# Shuffle the data to ensure genres are mixed randomly
np.random.shuffle(data)

# Calculate the 80/20 split index
split_idx = int(len(data) * 0.8)

# Split the data
train_data = data[:split_idx]
test_data = data[split_idx:]

# Save to the required folder structure
np.save(os.path.join(SPLIT_DIR, "train.npy"), train_data)
np.save(os.path.join(SPLIT_DIR, "test.npy"), test_data)
