import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=512, latent_dim=64, seq_len=64):
        """
        Unsupervised LSTM Autoencoder for Multi-Genre Music Generation.
        Matches Task 1 Mathematical Formulation: z = f(X), X_hat = g(z)
        """
        super(LSTMAutoencoder, self).__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        # ---------------- ENCODER ----------------
        # Compresses the sequence (X) into hidden state
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        # Maps hidden state to latent vector (z)
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)

        # ---------------- DECODER ----------------
        # Maps latent vector back to hidden dimension size
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)

        # FIX 1: Let the LSTM think in high-dimensional space (hidden_dim -> hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        # FIX 2: Add a dedicated output layer to map the LSTM's timeline to the 128 piano keys
        self.decoder_out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, Input_Dim)

        # 1. Encode
        _, (h_n, _) = self.encoder_lstm(x)  # Get the final hidden state of the sequence
        h_n = h_n.squeeze(0)  # Shape: (Batch, Hidden_Dim)
        z = self.encoder_fc(h_n)  # Shape: (Batch, Latent_Dim)

        # 2. Decode
        z_repeated = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        dec_in = torch.relu(self.decoder_fc(z_repeated))

        # FIX 3: Pass through LSTM, then translate through the Linear layer
        dec_out, _ = self.decoder_lstm(dec_in)  # Shape: (Batch, Seq_Len, Hidden_Dim)
        logits = self.decoder_out(dec_out)  # Shape: (Batch, Seq_Len, Input_Dim)

        # 3. Final Output Activation
        reconstruction = torch.sigmoid(logits)

        return reconstruction, z