"""
Voxtral — assemblage complet du modèle (Section 2).

Combine :
  1. VoxtralAudioEncoder  (Whisper large-v3 avec traitement par chunks)
  2. AudioLanguageAdapter  (MLP de sous-échantillonnage temporel 4x)
  3. VoxtralDecoder        (backbone LM Mistral)

Tokens spéciaux utilisés à l'inférence :
  <repeat>     → tâche de transcription
  <next>       → continuation / tâche QA
  <transcribe> → mode transcription dédié (pas de prompt texte requis)

Passe avant (entraînement) :
  audio → encodeur → adaptateur → [audio_embeds | tokens_texte] → décodeur → logits

Passe avant (inférence) :
  audio → encodeur → adaptateur → decoder.generate(audio_embeds, prompt)
"""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple

from .audio_encoder import VoxtralAudioEncoder, WHISPER_LARGE_V3_CONFIG
from .adapter import AudioLanguageAdapter
from .decoder import VoxtralDecoder, VoxtralConfig


# ---------------------------------------------------------------------------
# Configurations prédéfinies (Mini et Small)
# ---------------------------------------------------------------------------

VOXTRAL_MINI_CONFIG = VoxtralConfig(
    vocab_size=32_768,
    hidden_size=3072,
    n_layers=36,
    n_heads=24,
    n_kv_heads=8,
    ffn_hidden_size=9216,
    encoder_dim=1280,
    downsample_factor=4,
    model_type="voxtral-mini",
)

VOXTRAL_SMALL_CONFIG = VoxtralConfig(
    vocab_size=32_768,
    hidden_size=5120,
    n_layers=56,
    n_heads=32,
    n_kv_heads=8,
    ffn_hidden_size=14_336,
    encoder_dim=1280,
    downsample_factor=4,
    model_type="voxtral-small",
)


# ---------------------------------------------------------------------------
# Modèle Voxtral
# ---------------------------------------------------------------------------

class Voxtral(nn.Module):
    """
    Modèle Voxtral bout-en-bout.

    Nombre de paramètres (approximatif, d'après le Tableau 1 du papier) :
      Mini  : encodeur 640M + adaptateur 25M + emb_texte 400M + décodeur 3,6B  = 4,7B total
      Small : encodeur 640M + adaptateur 52M + emb_texte 670M + décodeur 22,9B = 24,3B total
    """

    def __init__(self, config: VoxtralConfig):
        super().__init__()
        self.config = config

        # 1. Encodeur audio (basé sur Whisper large-v3)
        self.audio_encoder = VoxtralAudioEncoder(**WHISPER_LARGE_V3_CONFIG)

        # 2. Adaptateur audio-langage (sous-échantillonnage + projection vers la dim du décodeur)
        self.adapter = AudioLanguageAdapter(
            encoder_dim=config.encoder_dim,
            decoder_dim=config.hidden_size,
            downsample_factor=config.downsample_factor,
        )

        # 3. Décodeur de langage (basé sur Mistral)
        self.decoder = VoxtralDecoder(config)

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Pipeline complet d'encodage audio : forme d'onde → embeddings prêts pour le décodeur.

        Args :
            audio : (B, T_samples) forme d'onde brute à 16 kHz

        Retour :
            audio_embeds : (B, T_réduit, hidden_size) à 12,5 Hz de fréquence effective
        """
        encoder_out = self.audio_encoder(audio)   # (B, T_50hz, 1280)
        return self.adapter(encoder_out)           # (B, T_12.5hz, hidden_size)

    def forward(
        self,
        audio: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        audio_embeds: Optional[torch.Tensor] = None,
        audio_positions: Optional[List[Tuple[int, int]]] = None,
    ):
        """
        Args :
            audio           : (B, T_samples) forme d'onde brute — si None, audio_embeds doit être fourni
            input_ids       : (B, T_text) séquence texte tokenisée
            attention_mask  : (B, T_total) masque de padding
            labels          : (B, T_total) cibles pour la loss CE (-100 = ignorer)
            audio_embeds    : embeddings audio pré-calculés (passe encodeur+adaptateur)
            audio_positions : où insérer les tokens audio dans la séquence

        Retour :
            dict avec les clés : logits, loss (optionnel), audio_embeds (pour le cache)
        """
        if audio_embeds is None and audio is not None:
            audio_embeds = self.encode_audio(audio)

        logits, loss, _ = self.decoder(
            input_ids=input_ids,
            audio_embeds=audio_embeds,
            audio_positions=audio_positions,
            attention_mask=attention_mask,
            labels=labels,
        )

        return {"logits": logits, "loss": loss, "audio_embeds": audio_embeds}

    @torch.no_grad()
    def transcribe(
        self,
        audio: torch.Tensor,
        tokenizer,
        max_new_tokens: int = 256,
    ) -> List[str]:
        """
        Méthode utilitaire : transcrit l'audio en utilisant le token spécial <transcribe>.

        Args :
            audio     : (B, T_samples) forme d'onde à 16 kHz
            tokenizer : tokenizer HuggingFace avec les tokens spéciaux Voxtral

        Retour :
            liste de chaînes transcrites, une par élément du batch
        """
        audio_embeds = self.encode_audio(audio)
        B = audio_embeds.shape[0]

        # Construction du prompt : <bos> <transcribe>
        transcribe_ids = torch.tensor(
            [[self.config.bos_token_id, self.config.transcribe_token_id]],
            device=audio_embeds.device,
        ).expand(B, -1)

        generated = self.decoder.generate(
            input_ids=transcribe_ids,
            audio_embeds=audio_embeds,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            eos_token_id=self.config.eos_token_id,
        )
        return [tokenizer.decode(ids.tolist(), skip_special_tokens=True) for ids in generated]

    @torch.no_grad()
    def answer(
        self,
        audio: torch.Tensor,
        question: str,
        tokenizer,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> List[str]:
        """
        Répond à une question texte sur l'audio fourni.

        Construit le prompt :
          <bos> [audio_embeds] <next> [tokens_question] [début_réponse]
        """
        audio_embeds = self.encode_audio(audio)
        B = audio_embeds.shape[0]

        question_ids = tokenizer.encode(question, add_special_tokens=False)
        prompt_ids = (
            [self.config.bos_token_id]
            + [self.config.next_token_id]
            + question_ids
        )
        input_ids = torch.tensor([prompt_ids], device=audio_embeds.device).expand(B, -1)

        generated = self.decoder.generate(
            input_ids=input_ids,
            audio_embeds=audio_embeds,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            eos_token_id=self.config.eos_token_id,
        )
        return [tokenizer.decode(ids.tolist(), skip_special_tokens=True) for ids in generated]

    @classmethod
    def from_pretrained_mini(cls) -> "Voxtral":
        return cls(VOXTRAL_MINI_CONFIG)

    @classmethod
    def from_pretrained_small(cls) -> "Voxtral":
        return cls(VOXTRAL_SMALL_CONFIG)
