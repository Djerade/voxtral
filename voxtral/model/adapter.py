"""
Adaptateur Audio-Langage (Section 2.2).

L'encodeur Whisper produit des sorties à 50 Hz (1 embedding toutes les 20ms).
C'est trop dense pour le décodeur de langage : 30 minutes d'audio produiraient 90 000 tokens.

Solution : un MLP qui sous-échantillonne l'axe temporel d'un facteur 4x,
donnant une fréquence effective de 12,5 Hz (1 embedding toutes les 80ms).

Cela permet à Voxtral de traiter jusqu'à 40 minutes d'audio dans 32K tokens :
  40 min × 60 s × 12,5 Hz = 30 000 frames < 32 768 longueur de contexte.

Ablation du papier (Section 5.2) :
  - 50 Hz (1x) : longues séquences, inférence lente
  - 25 Hz (2x) : ASR similaire, mais aucun gain en compréhension
  - 12,5 Hz (4x) : OPTIMAL — ASR maintenu, +1,5 % sur Llama QA vs 50 Hz
  - 6,25 Hz (8x) : dégradation WER > 1 % sur FLEURS français
"""

from typing import Optional

import torch
import torch.nn as nn


class AudioLanguageAdapter(nn.Module):
    """
    Adaptateur MLP avec sous-échantillonnage temporel.

    Concatène `downsample_factor` embeddings audio consécutifs sur l'axe des features,
    puis projette vers la dimension cachée du décodeur de langage.

    Exemple : downsample_factor=4, encoder_dim=1280, decoder_dim=4096
      Entrée  : (B, T, 1280)
      Fusion  : (B, T/4, 4 × 1280) = (B, T/4, 5120)
      Sortie  : (B, T/4, 4096)
    """

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        downsample_factor: int = 4,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.downsample_factor = downsample_factor
        merged_dim = encoder_dim * downsample_factor
        hidden_dim = hidden_dim or merged_dim

        self.mlp = nn.Sequential(
            nn.Linear(merged_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, decoder_dim),
        )
        self.norm = nn.LayerNorm(decoder_dim)

    def forward(self, audio_embeds: torch.Tensor) -> torch.Tensor:
        """
        Args :
            audio_embeds : (B, T, encoder_dim) — sortie encodeur à 50 Hz

        Retour :
            adapté : (B, T // downsample_factor, decoder_dim) — à 12,5 Hz
        """
        B, T, C = audio_embeds.shape
        k = self.downsample_factor

        # Tronque au multiple de k
        T_trimmed = (T // k) * k
        x = audio_embeds[:, :T_trimmed, :]       # (B, T', C)

        # Fusionne k frames consécutives en un seul super-frame
        x = x.view(B, T_trimmed // k, k * C)     # (B, T'/k, k*C)

        x = self.mlp(x)
        return self.norm(x)                       # (B, T'/k, decoder_dim)
