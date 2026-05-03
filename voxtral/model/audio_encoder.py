"""
Encodeur audio basé sur Whisper large-v3.

Décisions architecturales clés du papier (Section 2.1) :
- Entrée : forme d'onde brute → spectrogramme log-Mel (128 bins Mel, hop 160)
- Le stem convolutionnel réduit la résolution temporelle par 2 → fréquence d'échantillonnage 50 Hz
- Champ réceptif fixe de 30 secondes : l'audio est découpé en chunks traités indépendamment
- Les encodages positionnels absolus sont RÉINITIALISÉS pour chaque chunk (équivalent à une attention par chunk)
- Les audios courts sont paddés au prochain multiple de 30 secondes
- Les embeddings de chaque chunk sont concaténés en sortie pour former une représentation unifiée
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

SAMPLE_RATE = 16_000
HOP_LENGTH = 160           # 10ms par frame
N_MEL_BINS = 128
CHUNK_LENGTH = 30          # secondes
CHUNK_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE          # 480 000 échantillons
CHUNK_FRAMES = CHUNK_SAMPLES // HOP_LENGTH          # 3 000 frames
ENCODER_FRAME_RATE = SAMPLE_RATE // HOP_LENGTH // 2  # 50 Hz (après réduction /2 du stem conv)


# ---------------------------------------------------------------------------
# Spectrogramme log-Mel
# ---------------------------------------------------------------------------

def log_mel_spectrogram(
    audio: torch.Tensor,          # (B, T) ou (T,)
    n_mels: int = N_MEL_BINS,
    hop_length: int = HOP_LENGTH,
    n_fft: int = 400,
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor:
    """Calcule le spectrogramme log-Mel selon la convention Whisper."""
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)

    window = torch.hann_window(n_fft, device=audio.device)
    stft = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        return_complex=True,
    )  # (B, n_fft//2+1, frames)

    magnitudes = stft.abs() ** 2

    mel_filters = _mel_filterbank(sample_rate, n_fft, n_mels, device=audio.device)
    mel_spec = torch.einsum("f m, b f t -> b m t", mel_filters, magnitudes)

    log_mel = torch.clamp(mel_spec, min=1e-10).log10()
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)
    log_mel = (log_mel + 4.0) / 4.0
    return log_mel  # (B, n_mels, T)


def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    device: torch.device,
) -> torch.Tensor:
    """Banque de filtres Mel triangulaires — forme (n_fft//2+1, n_mels)."""
    def hz_to_mel(hz):
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    low_hz, high_hz = 0.0, sample_rate / 2.0
    low_mel, high_mel = hz_to_mel(low_hz), hz_to_mel(high_hz)
    mel_points = torch.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = torch.tensor([mel_to_hz(m.item()) for m in mel_points])
    bin_points = torch.floor((n_fft + 1) * hz_points / sample_rate).long()

    n_freqs = n_fft // 2 + 1
    filters = torch.zeros(n_freqs, n_mels, device=device)
    for m in range(n_mels):
        start, center, end = bin_points[m], bin_points[m + 1], bin_points[m + 2]
        for k in range(n_freqs):
            if start <= k < center and center > start:
                filters[k, m] = (k - start) / (center - start)
            elif center <= k <= end and end > center:
                filters[k, m] = (end - k) / (end - center)
    return filters


# ---------------------------------------------------------------------------
# Blocs de l'encodeur style Whisper
# ---------------------------------------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(attn)


class WhisperEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class WhisperConvStem(nn.Module):
    """Deux convolutions 1-D qui réduisent la résolution temporelle par 2."""
    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, n_mels, T)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))  # (B, d_model, T/2)
        return x.transpose(1, 2)   # (B, T/2, d_model)


# ---------------------------------------------------------------------------
# Encodeur principal
# ---------------------------------------------------------------------------

class VoxtralAudioEncoder(nn.Module):
    """
    Encodeur de style Whisper large-v3 avec traitement par chunks pour les audios longs.

    Architecture :
      log-Mel → stem conv (réduction 2x) → encodage positionnel sinusoïdal → N blocs transformer

    Pour les audios de plus de 30 s, le spectrogramme est découpé en chunks de 30 secondes.
    Chaque chunk est encodé indépendamment avec les encodages positionnels réinitialisés.
    Les embeddings de tous les chunks sont concaténés en sortie.
    """

    def __init__(
        self,
        n_mels: int = N_MEL_BINS,
        d_model: int = 1280,       # Whisper large-v3
        n_heads: int = 20,
        n_layers: int = 32,
        ffn_dim: int = 5120,
        dropout: float = 0.0,
        chunk_frames: int = CHUNK_FRAMES,
    ):
        super().__init__()
        self.d_model = d_model
        self.chunk_frames = chunk_frames  # 3000 frames spectrogramme = 30s

        # Après le stem conv, 3000 frames → 1500 frames par chunk (50 Hz effectif)
        self.n_positions = chunk_frames // 2

        self.conv_stem = WhisperConvStem(n_mels, d_model)
        self.pos_embedding = nn.Embedding(self.n_positions, d_model)
        self.blocks = nn.ModuleList([
            WhisperEncoderBlock(d_model, n_heads, ffn_dim, dropout)
            for _ in range(n_layers)
        ])
        self.ln_post = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self._init_pos_embedding()

    def _init_pos_embedding(self):
        """Encodages positionnels sinusoïdaux (style Whisper), non entraînables."""
        pos = torch.arange(self.n_positions).unsqueeze(1)
        dim = torch.arange(0, self.d_model, 2)
        angles = pos / (10000 ** (dim / self.d_model))
        pe = torch.zeros(self.n_positions, self.d_model)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        self.pos_embedding.weight.data.copy_(pe)
        self.pos_embedding.weight.requires_grad = False  # encodage fixe, non appris

    def _pad_to_chunk_multiple(self, mel: torch.Tensor) -> torch.Tensor:
        """Padde la dimension temporelle du spectrogramme au prochain multiple de chunk_frames."""
        T = mel.shape[-1]
        remainder = T % self.chunk_frames
        if remainder != 0:
            pad = self.chunk_frames - remainder
            mel = F.pad(mel, (0, pad))
        return mel

    def _encode_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        """
        Encode un seul chunk de 30 secondes.

        chunk  : (B, n_mels, chunk_frames)
        retour : (B, n_positions, d_model)
        """
        x = self.conv_stem(chunk)        # (B, n_positions, d_model)
        positions = torch.arange(x.shape[1], device=x.device)
        x = self.dropout(x + self.pos_embedding(positions))
        for block in self.blocks:
            x = block(x)
        return self.ln_post(x)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args :
            audio : forme d'onde brute (B, T_samples) ou spectrogramme log-Mel (B, n_mels, T_frames).

        Retour :
            embeddings : (B, n_chunks * n_positions, d_model) à 50 Hz de fréquence effective
        """
        # Accepte soit la forme d'onde brute, soit un mel pré-calculé
        if audio.dim() == 2 and audio.shape[1] > N_MEL_BINS:
            # Traité comme forme d'onde brute → calcul du mel
            mel = log_mel_spectrogram(audio)  # (B, n_mels, T)
        else:
            mel = audio  # Déjà un spectrogramme mel

        mel = self._pad_to_chunk_multiple(mel)  # (B, n_mels, T_padded)

        n_chunks = mel.shape[-1] // self.chunk_frames
        chunk_embeddings = []
        for i in range(n_chunks):
            start = i * self.chunk_frames
            end = start + self.chunk_frames
            chunk = mel[:, :, start:end]
            emb = self._encode_chunk(chunk)  # (B, n_pos, d_model)
            chunk_embeddings.append(emb)

        # Concaténation de tous les chunks sur l'axe temporel
        return torch.cat(chunk_embeddings, dim=1)  # (B, total_frames, d_model)


# ---------------------------------------------------------------------------
# Configuration de référence Whisper large-v3
# ---------------------------------------------------------------------------

WHISPER_LARGE_V3_CONFIG = dict(
    n_mels=128,
    d_model=1280,
    n_heads=20,
    n_layers=32,
    ffn_dim=5120,
)
