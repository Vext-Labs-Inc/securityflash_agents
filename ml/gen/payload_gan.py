"""
VEXT Brain - GAN Payload Generation (#65)

Generative Adversarial Network for synthesizing novel
security payloads. Generator produces character sequences,
discriminator judges payload quality.

Depends on: #37 (bayesian_fuzzer.py) for fuzzer integration.
Integrates with: bayesian_fuzzer.py — payload generation.

Usage:
    gan = PayloadGAN(vocab_size=128, seq_len=64)
    payloads = gan.generate(n=10)
    gan.train_step(real_payloads)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Common payload vocabulary (printable ASCII + common injection chars)
PAYLOAD_CHARS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 <>\"'`;/\\(){}[]|&=#!@$%^*-+_.,?:\n\t")


class PayloadGAN:
    """
    Wasserstein GAN for security payload generation.

    Generator: noise → character sequence.
    Discriminator: character sequence → real/fake score.
    """

    def __init__(
        self,
        vocab_size: int = 128,
        seq_len: int = 64,
        latent_dim: int = 32,
        hidden_dim: int = 64,
    ):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        s_l = np.sqrt(2.0 / latent_dim)
        s_h = np.sqrt(2.0 / hidden_dim)
        flat_dim = seq_len * vocab_size

        # Generator: latent → hidden → sequence logits
        self.G_W1 = np.random.randn(hidden_dim, latent_dim).astype(np.float32) * s_l
        self.G_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.G_W2 = np.random.randn(hidden_dim, hidden_dim).astype(np.float32) * s_h
        self.G_b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.G_W3 = np.random.randn(flat_dim, hidden_dim).astype(np.float32) * s_h
        self.G_b3 = np.zeros(flat_dim, dtype=np.float32)

        # Discriminator: sequence → hidden → score
        s_f = np.sqrt(2.0 / flat_dim)
        self.D_W1 = np.random.randn(hidden_dim, flat_dim).astype(np.float32) * s_f
        self.D_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.D_W2 = np.random.randn(1, hidden_dim).astype(np.float32) * s_h
        self.D_b2 = np.zeros(1, dtype=np.float32)

        self._char_to_idx = {c: i for i, c in enumerate(PAYLOAD_CHARS[:vocab_size])}
        self._idx_to_char = {i: c for c, i in self._char_to_idx.items()}

        self._n_gen = 0
        self._n_train = 0

    def _leaky_relu(self, x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    def _generator_forward(self, z: np.ndarray) -> np.ndarray:
        """Generator: latent → sequence logits."""
        h1 = self._leaky_relu(self.G_W1 @ z + self.G_b1)
        h2 = self._leaky_relu(self.G_W2 @ h1 + self.G_b2)
        logits = self.G_W3 @ h2 + self.G_b3
        return logits.reshape(self.seq_len, self.vocab_size)

    def _discriminator_forward(self, seq_onehot: np.ndarray) -> float:
        """Discriminator: sequence → realness score."""
        flat = seq_onehot.flatten()
        if len(flat) > self.D_W1.shape[1]:
            flat = flat[:self.D_W1.shape[1]]
        elif len(flat) < self.D_W1.shape[1]:
            flat = np.pad(flat, (0, self.D_W1.shape[1] - len(flat)))
        h1 = self._leaky_relu(self.D_W1 @ flat + self.D_b1)
        return float(self.D_W2 @ h1 + self.D_b2)

    def _sample_from_logits(self, logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Sample character indices from logits."""
        indices = []
        for t in range(len(logits)):
            scaled = logits[t] / temperature
            exp = np.exp(scaled - scaled.max())
            probs = exp / exp.sum()
            idx = np.random.choice(len(probs), p=probs)
            indices.append(idx)
        return np.array(indices)

    def _encode_payload(self, payload: str) -> np.ndarray:
        """Encode payload to one-hot sequence."""
        onehot = np.zeros((self.seq_len, self.vocab_size), dtype=np.float32)
        for i, ch in enumerate(payload[:self.seq_len]):
            idx = self._char_to_idx.get(ch, 0)
            onehot[i, idx] = 1.0
        return onehot

    def _decode_indices(self, indices: np.ndarray) -> str:
        """Decode character indices to string."""
        chars = []
        for idx in indices:
            ch = self._idx_to_char.get(int(idx), '?')
            chars.append(ch)
        return ''.join(chars).rstrip('\x00')

    def generate(self, n: int = 10, temperature: float = 0.8) -> List[str]:
        """Generate n payloads."""
        payloads = []
        for _ in range(n):
            z = np.random.randn(self.latent_dim).astype(np.float32)
            logits = self._generator_forward(z)
            indices = self._sample_from_logits(logits, temperature)
            payload = self._decode_indices(indices)
            payloads.append(payload)

        self._n_gen += n
        return payloads

    def train_step(
        self,
        real_payloads: List[str],
        lr_d: float = 0.0001,
        lr_g: float = 0.0001,
        n_critic: int = 5,
    ) -> Dict[str, float]:
        """One WGAN training step."""
        # Train discriminator
        d_loss_total = 0.0
        for _ in range(n_critic):
            # Real samples
            for payload in real_payloads[:4]:
                real = self._encode_payload(payload)
                d_real = self._discriminator_forward(real)

                # Fake samples
                z = np.random.randn(self.latent_dim).astype(np.float32)
                logits = self._generator_forward(z)
                fake_onehot = np.zeros_like(logits)
                for t in range(self.seq_len):
                    fake_onehot[t, int(np.argmax(logits[t]))] = 1.0
                d_fake = self._discriminator_forward(fake_onehot)

                # WGAN loss: maximize D(real) - D(fake)
                d_loss = d_fake - d_real
                d_loss_total += d_loss

                # Update discriminator
                flat_real = real.flatten()[:self.D_W1.shape[1]]
                flat_fake = fake_onehot.flatten()[:self.D_W1.shape[1]]
                self.D_W1 -= lr_d * np.outer(np.ones(self.hidden_dim) * d_loss * 0.01, flat_fake - flat_real)

                # Weight clipping (WGAN)
                self.D_W1 = np.clip(self.D_W1, -0.01, 0.01)
                self.D_W2 = np.clip(self.D_W2, -0.01, 0.01)

        # Train generator
        z = np.random.randn(self.latent_dim).astype(np.float32)
        logits = self._generator_forward(z)
        fake_onehot = np.zeros_like(logits)
        for t in range(self.seq_len):
            fake_onehot[t, int(np.argmax(logits[t]))] = 1.0
        g_loss = -self._discriminator_forward(fake_onehot)

        # Update generator (simplified)
        noise = np.random.randn(*self.G_W3.shape).astype(np.float32) * 0.01
        self.G_W3 -= lr_g * g_loss * noise

        self._n_train += 1
        return {"d_loss": d_loss_total / max(n_critic * len(real_payloads[:4]), 1), "g_loss": g_loss}

    def get_stats(self) -> Dict[str, float]:
        return {"n_generated": self._n_gen, "n_train_steps": self._n_train}

    def save(self, path: str):
        np.savez(path, G_W1=self.G_W1, G_b1=self.G_b1,
                 G_W2=self.G_W2, G_b2=self.G_b2,
                 G_W3=self.G_W3, G_b3=self.G_b3,
                 D_W1=self.D_W1, D_b1=self.D_b1,
                 D_W2=self.D_W2, D_b2=self.D_b2)

    def load(self, path: str):
        d = np.load(path)
        self.G_W1, self.G_b1 = d["G_W1"], d["G_b1"]
        self.G_W2, self.G_b2 = d["G_W2"], d["G_b2"]
        self.G_W3, self.G_b3 = d["G_W3"], d["G_b3"]
        self.D_W1, self.D_b1 = d["D_W1"], d["D_b1"]
        self.D_W2, self.D_b2 = d["D_W2"], d["D_b2"]
