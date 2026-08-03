# 🎵 Unsupervised Multi-Genre Music Synthesis Pipeline

An end-to-end deep learning framework for symbolic MIDI music generation. This repository implements a progressive suite of unsupervised generative architectures—from **LSTM Autoencoders** and **Variational Autoencoders (VAEs)** to **Causal Autoregressive Transformers** fine-tuned via **Reinforcement Learning from Human Feedback (RLHF)**.

---

## 🌟 Key Features & Architectural Progression

Our framework approaches symbolic music generation as an unsupervised sequence modeling problem across four progressive milestones:

1. **Task 1: LSTM Sequence-to-Sequence Autoencoder**
   * Encodes variable-length MIDI sequences into a dense continuous representation ($z \in \mathbb{R}^{256}$).
   * Employs bidirectional encoding and context-broadcasting to solve temporal decoder memory degradation ("LSTM Amnesia").

2. **Task 2: Variational Autoencoder (VAE)**
   * Transitions from a deterministic vector to a continuous probabilistic latent manifold using the reparameterization trick.
   * Utilizes **$\beta$-KL Annealing** over the first 50 epochs to completely eliminate **Posterior Collapse**.
   * Increases rhythmic diversity by **+199.7%** over the deterministic baseline while filtering out harmonic noise.

3. **Task 3: Autoregressive Music Transformer**
   * Decoder-only architecture equipped with causal masking and Multi-Head Self-Attention ($8$ heads, $4$ layers).
   * Models long-horizon musical dependencies without vanishing gradients, achieving a near-bound sequence **Perplexity of 1.0341**.

4. **Task 4: RLHF Alignment & Stochastic Bernoulli Sampling**
   * Fine-tunes the autoregressive prior using the **REINFORCE** policy gradient algorithm based on subjective listening heuristics.
   * Replaces rigid binary probability thresholds with **Stochastic Bernoulli Sampling**, resolving "Threshold Collapse" (generative silence) and raising the Mean Opinion Score (MOS) from **3.83 to 5.0**.

---

## 📊 Benchmark Metrics & Quantitative Results

| Architecture | Loss Metric | Rhythm Diversity Score ($\uparrow$) | Unique Pitches Used | Subjective Listening Score (1-5) |
| :--- | :--- | :---: | :---: | :---: |
| **Markov Baseline** | N/A | 0.0810 | 24.0 | 1.20 |
| **Task 1: LSTM Autoencoder** | MSE: `~0.124` | 0.2199 | 18.0 | 2.60 |
| **Task 2: VAE (KL-Annealed)** | Total Loss: `~0.312` | **0.6592** | **16.0** | 3.40 |
| **Task 3: Music Transformer** | Perplexity: **1.0341** | 0.5820 | 16.0 | 3.83 |
| **Task 4: RLHF Aligned** | Reward: **+4.85** | 0.6410 | 16.0 | **5.00** |

---

## 📂 Project Structure

```text
.
├── data/
│   ├── raw_midi/               # Raw MIDI dataset (Lakh MIDI subset)
│   └── processed_tensors/      # Quantized binary piano-roll tensors (.pt)
├── models/
│   ├── lstm_ae.py              # Task 1: LSTM Autoencoder model definition
│   ├── vae.py                  # Task 2: VAE with reparameterization & KL loss
│   ├── transformer.py          # Task 3: Causal Decoder-Only Transformer
│   └── rlhf.py                 # Task 4: REINFORCE policy gradient tuner
├── plots/
│   ├── ae_loss.png             # Training loss curves for Task 1
│   ├── vae_loss.png            # Reconstruction vs KL loss curve for Task 2
│   ├── transformer_metrics.png # BCE Loss & Perplexity plot for Task 3
│   └── metric_comparison.png   # Terminal metric evaluation screenshot
├── generate.py                 # MIDI sample generation script
├── train.py                    # Main model training pipeline
├── requirements.txt            # Python dependencies
└── README.md
