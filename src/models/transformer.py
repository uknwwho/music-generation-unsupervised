import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        """
        Injects information about the relative or absolute position of the tokens in the sequence.
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model) for batch_first
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MusicTransformer(nn.Module):
    def __init__(self, input_dim=128, d_model=256, nhead=8, num_layers=4, dim_feedforward=512, dropout=0.1):
        """
        Autoregressive Decoder-Only Transformer for Music Generation.
        Predicts the probability of the next note based on the sequence history.
        """
        super(MusicTransformer, self).__init__()
        self.d_model = d_model

        # 1. Map 128 piano keys to continuous embedding-like space
        self.input_fc = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        # 2. Transformer Decoder blocks (we use EncoderLayer + Causal Mask for autoregression)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layers, num_layers)

        # 3. Map back to 128 piano keys
        self.output_fc = nn.Linear(d_model, input_dim)

    def generate_square_subsequent_mask(self, sz):
        """
        Creates a causal mask to prevent the model from looking into the future.
        Upper triangle is filled with -inf, lower triangle is 0.
        """
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, x):
        # x shape: (Batch, Seq_Len, Input_Dim)
        seq_len = x.size(1)

        # Scale and add positional encoding
        x = self.input_fc(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        # Generate mask and ensure it's on the same device as the data (CPU/GPU)
        causal_mask = self.generate_square_subsequent_mask(seq_len).to(x.device)

        # Pass through transformer with the causal mask active
        out = self.transformer(x, mask=causal_mask, is_causal=True)

        # Convert back to 128-key logits and apply sigmoid for probabilities
        logits = self.output_fc(out)
        probabilities = torch.sigmoid(logits)

        return probabilities