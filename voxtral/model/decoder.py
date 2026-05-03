"""
Décodeur de langage multimodal (Section 2.3).

Voxtral réutilise un modèle de langage Mistral existant comme décodeur :
  - Voxtral Mini  → backbone Ministral 3B
  - Voxtral Small → backbone Mistral Small 3.1 24B

Le décodeur reçoit une séquence de tokens pouvant être :
  - Des embeddings de tokens texte (tokens LLM standard)
  - Des embeddings audio projetés par l'adaptateur

Tokens spéciaux ajoutés par Voxtral (Sections 3.1 & 3.2) :
  <repeat>     — signale la répétition audio-vers-texte (mode transcription)
  <next>       — signale la continuation cross-modale
  <transcribe> — token de mode transcription dédié (pas de prompt texte nécessaire)

Ce fichier implémente :
  1. VoxtralConfig      — hyperparamètres
  2. MistralDecoderBlock — un bloc décodeur transformer (GQA + SwiGLU + RMSNorm)
  3. VoxtralDecoder     — le décodeur autorégressif complet avec support multimodal
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, List, Tuple


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class VoxtralConfig:
    # Dimensions du backbone de langage
    vocab_size: int = 32_768
    hidden_size: int = 4096       # 4096 pour Small, 3072 pour Mini
    n_layers: int = 32
    n_heads: int = 32             # têtes de requête
    n_kv_heads: int = 8           # têtes clé/valeur (GQA)
    ffn_hidden_size: int = 14_336 # dimension intermédiaire SwiGLU
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 32_768  # fenêtre de contexte 32K
    rope_theta: float = 1_000_000.0        # fréquence de base RoPE
    dropout: float = 0.0

    # Composants audio
    encoder_dim: int = 1280       # dimension de sortie Whisper large-v3
    downsample_factor: int = 4    # sous-échantillonnage temporel de l'adaptateur

    # IDs des tokens spéciaux (assignés à la création du tokenizer)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    repeat_token_id: int = 3      # <repeat>
    next_token_id: int = 4        # <next>
    transcribe_token_id: int = 5  # <transcribe>

    # Variante
    model_type: str = "voxtral-small"  # ou "voxtral-mini"


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


# ---------------------------------------------------------------------------
# Encodages Positionnels Rotatifs (RoPE)
# ---------------------------------------------------------------------------

def precompute_freqs_cis(
    dim: int,
    max_seq_len: int,
    theta: float = 1_000_000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Précalcule les exponentielles complexes pour RoPE."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Applique RoPE aux tenseurs requête et clé."""
    # xq/xk : (B, T, n_heads, head_dim)
    def rotate(x):
        x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_rot = x_ * freqs_cis.unsqueeze(0).unsqueeze(2)
        return torch.view_as_real(x_rot).flatten(-2).type_as(x)

    return rotate(xq), rotate(xk)


# ---------------------------------------------------------------------------
# Attention par Requêtes Groupées (GQA)
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    def __init__(self, config: VoxtralConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.hidden_size // config.n_heads
        self.n_rep = config.n_heads // config.n_kv_heads  # facteur de répétition des têtes KV

        self.wq = nn.Linear(config.hidden_size, config.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, config.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.hidden_size, config.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        xq = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        xk = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        xv = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            xk = torch.cat([past_k, xk], dim=1)
            xv = torch.cat([past_v, xv], dim=1)

        new_cache = (xk, xv)

        # Expansion des têtes KV pour correspondre aux têtes Q (GQA)
        xk = xk.repeat_interleave(self.n_rep, dim=2)
        xv = xv.repeat_interleave(self.n_rep, dim=2)

        # (B, n_heads, T, head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=mask, is_causal=(mask is None))
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out), new_cache


# ---------------------------------------------------------------------------
# Réseau Feed-Forward SwiGLU
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    def __init__(self, config: VoxtralConfig):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.ffn_hidden_size, bias=False)
        self.up   = nn.Linear(config.hidden_size, config.ffn_hidden_size, bias=False)
        self.down = nn.Linear(config.ffn_hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ---------------------------------------------------------------------------
# Bloc décodeur
# ---------------------------------------------------------------------------

class MistralDecoderBlock(nn.Module):
    def __init__(self, config: VoxtralConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn      = GroupedQueryAttention(config)
        self.ffn_norm  = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn       = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple] = None,
    ) -> Tuple[torch.Tensor, Tuple]:
        h, new_cache = self.attn(self.attn_norm(x), freqs_cis, mask, kv_cache)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


# ---------------------------------------------------------------------------
# Décodeur complet
# ---------------------------------------------------------------------------

class VoxtralDecoder(nn.Module):
    """
    Décodeur autorégressif Mistral étendu pour les entrées multimodales (audio + texte).

    La séquence d'entrée est un mélange de :
      - Embeddings de tokens texte  (depuis nn.Embedding)
      - Embeddings audio            (depuis l'adaptateur — projetés vers hidden_size)

    Le modèle ne distingue PAS les deux au niveau de l'attention ;
    les embeddings audio sont simplement traités comme des « soft tokens » supplémentaires.
    """

    def __init__(self, config: VoxtralConfig):
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList([MistralDecoderBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Partage des poids embeddings entrée/sortie (pratique courante)
        self.lm_head.weight = self.embed_tokens.weight

        # Précalcul des fréquences RoPE
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(
                config.hidden_size // config.n_heads,
                config.max_position_embeddings,
                config.rope_theta,
            ),
            persistent=False,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        audio_embeds: Optional[torch.Tensor] = None,
        audio_positions: Optional[List[Tuple[int, int]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Tuple]] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        """
        Args :
            input_ids       : (B, T_text) — IDs de tokens texte
            audio_embeds    : (B, T_audio, hidden_size) — sortie adaptateur, déjà projetée
            audio_positions : liste de (start, end) indiquant où insérer les tokens audio
                              dans la séquence combinée. None = audio en préfixe.
            attention_mask  : (B, T_total) — 1 pour les vrais tokens, 0 pour le padding
            kv_caches       : liste de tenseurs (k, v) par couche pour le décodage incrémental
            labels          : (B, T_total) — IDs cibles pour la loss entropie croisée

        Retour :
            logits         : (B, T_total, vocab_size)
            loss           : loss entropie croisée scalaire (seulement si labels fournis)
            new_kv_caches  : caches KV mis à jour
        """
        # Construction de la séquence d'embeddings combinée
        x = self._build_input_embeds(input_ids, audio_embeds, audio_positions)
        B, T, _ = x.shape

        # Fréquences RoPE pour les positions courantes
        freqs_cis = self.freqs_cis[:T]

        # Masque causal (utilise is_causal de F.scaled_dot_product_attention quand None)
        mask = None
        if attention_mask is not None:
            # Conversion du masque de padding en masque d'attention additif
            mask = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2) * -1e9

        new_kv_caches = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches else None
            x, new_cache = layer(x, freqs_cis, mask, cache)
            new_kv_caches.append(new_cache)

        x = self.norm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if labels is not None:
            # Décalage des logits et labels pour la prédiction du prochain token
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return logits, loss, new_kv_caches

    def _build_input_embeds(
        self,
        input_ids: Optional[torch.Tensor],
        audio_embeds: Optional[torch.Tensor],
        audio_positions: Optional[List[Tuple[int, int]]],
    ) -> torch.Tensor:
        """
        Fusionne les embeddings de tokens texte et les embeddings audio en une seule séquence.

        Stratégie par défaut quand audio_positions est None : [audio | texte].
        Quand audio_positions est fourni, l'audio est inséré aux positions spécifiées.
        """
        if audio_embeds is None and input_ids is not None:
            return self.embed_tokens(input_ids)

        if input_ids is None and audio_embeds is not None:
            return audio_embeds

        text_embeds = self.embed_tokens(input_ids)  # (B, T_text, H)

        if audio_positions is None:
            # Par défaut : préfixer les embeddings audio avant le texte
            return torch.cat([audio_embeds, text_embeds], dim=1)

        # Entrelacement de l'audio aux positions spécifiées (multi-tour audio+texte)
        # audio_positions : liste de (start_idx, end_idx) dans la séquence *combinée*
        # Version simplifiée — le code de production gérerait des positions variables par batch
        B, T_text, H = text_embeds.shape
        B_, T_audio, H_ = audio_embeds.shape
        assert B == B_ and H == H_

        total_len = T_text + T_audio
        combined = torch.zeros(B, total_len, H, device=text_embeds.device, dtype=text_embeds.dtype)

        audio_start, audio_end = audio_positions[0]
        combined[:, :audio_start, :] = text_embeds[:, :audio_start, :]
        combined[:, audio_start:audio_end, :] = audio_embeds
        combined[:, audio_end:, :] = text_embeds[:, audio_start:, :]
        return combined

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        audio_embeds: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Boucle de génération greedy ou par échantillonnage avec température."""
        eos_id = eos_token_id or self.config.eos_token_id

        logits, _, kv_caches = self.forward(input_ids=input_ids, audio_embeds=audio_embeds)
        next_token = self._sample(logits[:, -1, :], temperature, do_sample)
        generated = [next_token]

        for _ in range(max_new_tokens - 1):
            logits, _, kv_caches = self.forward(
                input_ids=next_token.unsqueeze(1),
                kv_caches=kv_caches,
            )
            next_token = self._sample(logits[:, -1, :], temperature, do_sample)
            generated.append(next_token)
            if (next_token == eos_id).all():
                break

        return torch.stack(generated, dim=1)  # (B, T_gen)

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, do_sample: bool) -> torch.Tensor:
        if not do_sample or temperature == 0:
            return logits.argmax(dim=-1)
        return torch.multinomial(F.softmax(logits / temperature, dim=-1), num_samples=1).squeeze(-1)
