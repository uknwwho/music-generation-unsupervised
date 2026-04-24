import torch
import torch.nn as nn


class LSTMVae(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256, latent_dim=64, seq_len=64):
        """
        Variational LSTM Autoencoder for Multi-Genre Music Generation.
        """
        super(LSTMVae, self).__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        # ---------------- ENCODER ----------------
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # ---------------- DECODER ----------------
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)

        # FIX 1: Let the LSTM think in high-dimensional space (hidden_dim -> hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        # FIX 2: Add a dedicated output layer to map the LSTM's timeline to piano keys
        self.decoder_out = nn.Linear(hidden_dim, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # 1. Encode
        _, (h_n, _) = self.encoder_lstm(x)
        h_n = h_n.squeeze(0)

        # 2. Get Distribution Parameters
        mu = self.fc_mu(h_n)
        logvar = self.fc_logvar(h_n)

        # 3. Sample Latent Vector z
        z = self.reparameterize(mu, logvar)

        # 4. Decode
        z_repeated = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        dec_in = torch.relu(self.decoder_fc(z_repeated))

        # FIX 3: Pass through LSTM, then translate through the Linear layer
        dec_out, _ = self.decoder_lstm(dec_in)
        logits = self.decoder_out(dec_out)

        reconstruction = torch.sigmoid(logits)

        return reconstruction, mu, logvar