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

## 🚀 Quickstart Guide

### 1. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/your-username/music-generation-dl.git
cd music-generation-dl
pip install -r requirements.txt
```

### 2. Data Preparation

Place your MIDI files inside `data/raw_midi/` and run the symbolic preprocessing pipeline to generate quantized piano-roll matrices (16 steps per bar, 128 pitch range):

```bash
python preprocess.py --input_dir data/raw_midi --output_dir data/processed_tensors --seq_len 300
```

### 3. Model Training

Run training sequentially for each task:

```bash
# Train LSTM Autoencoder (Task 1)
python train.py --model ae --epochs 150 --lr 1e-4

# Train VAE with KL-Annealing (Task 2)
python train.py --model vae --epochs 150 --kl_anneal_epochs 50

# Train Autoregressive Transformer (Task 3)
python train.py --model transformer --epochs 100 --batch_size 64

# Fine-tune Transformer via RLHF Policy Gradient (Task 4)
python train.py --model rlhf --pretrained_ckpt checkpoints/transformer.pt
```

### 4. Generating MIDI Samples

Generate new MIDI tracks using the trained models and stochastic Bernoulli sampling:

```bash
python generate.py --model rlhf --checkpoint checkpoints/rlhf_final.pt --output_dir samples/ --num_samples 10
```

---

## 💡 Key Engineering Breakthroughs

> **Fixing "Posterior Collapse" in VAEs:**
> During early VAE experiments, the network learned to ignore the encoder latent code because the KL loss penalized non-Gaussian distributions too early. Implementing a dynamic $\beta$-annealing schedule allowed the network to prioritize sequence reconstruction before enforcing the Gaussian constraint, unlocking a massive jump in rhythm diversity ($0.2199 \rightarrow 0.6592$).

> **Solving "Threshold Collapse" in Autoregressive Generation:**
> After RLHF fine-tuning, evaluating generated outputs with a hard probability cutoff ($P > 0.5$) resulted in absolute silence because policy gradients lowered raw confidence scores to avoid token spam penalties. Replacing hard cutoffs with **Stochastic Bernoulli Sampling** preserved subtle probabilities and restored rich, expressive polyphonic music.

---

## 👤 Author

**Muntasir Mamun Sakib**  
Department of Computer Science and Engineering  
BRAC University, Dhaka, Bangladesh
