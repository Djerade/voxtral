"""
Pipeline de pré-entraînement Voxtral (Section 3.1).

Deux patterns de pré-entraînement complémentaires utilisés en proportion égale :

1. Répétition Audio-vers-Texte  (<repeat>)
   ┌─────────────────────────────────────────────────────────────────┐
   │  <bos>  [audio_n]  <repeat>  [texte_n]  <eos>                  │
   └─────────────────────────────────────────────────────────────────┘
   Imite la reconnaissance vocale (ASR). Booste les performances de transcription.
   La loss est calculée uniquement sur les tokens texte_n (après <repeat>).

2. Continuation Cross-Modale  (<next>)
   ┌───────────────────────────────────────────────────────────────────────────────┐
   │  <bos>  [audio_1]  <next>  [texte_2]  [audio_3]  <next>  [texte_4]  ...  <eos>  │
   └───────────────────────────────────────────────────────────────────────────────┘
   Chaque audio_n est suivi du texte_{n+1} (le segment SUIVANT, pas le même).
   Booste la compréhension de la parole et le raisonnement cross-modal.
   La loss est calculée sur tous les segments texte.

Constat clé de l'ablation (Section 5.3) :
  - Répétition seule    → ASR fort, performance QA quasi nulle
  - Continuation seule  → QA fort, ~60 % WER sur l'ASR
  - Mélange 50/50       → maintient les deux capacités simultanément

Calendrier d'entraînement (Section 3.1) :
  Phase 1 : geler encodeur + décodeur, entraîner uniquement l'adaptateur (préchauffage)
  Phase 2 : entraîner tous les composants conjointement
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import random

from voxtral.model.voxtral import Voxtral, VoxtralConfig


# ---------------------------------------------------------------------------
# Structures de données
# ---------------------------------------------------------------------------

@dataclass
class AudioTextPair:
    """Une paire (chunk_audio, transcription) issue de l'étape de segmentation."""
    audio: torch.Tensor      # (T_samples,) à 16 kHz
    text: str                # transcription correspondante
    language: str = "en"


@dataclass
class PretrainingExample:
    """
    Un exemple d'entraînement complet construit à partir d'une ou plusieurs AudioTextPair.
    Contient les IDs de tokens combinés et le masque d'attention.
    """
    input_ids: torch.Tensor        # (T,)
    labels: torch.Tensor           # (T,) — -100 là où la loss est ignorée
    audio_segments: List[Tuple[torch.Tensor, int, int]]  # (audio, idx_début, idx_fin)
    pattern: str                   # "repeat" ou "continuation"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class VoxtralPretrainDataset(Dataset):
    """
    Dataset qui génère des exemples de pré-entraînement avec les deux patterns Voxtral.

    Attend une liste de séquences, où chaque séquence est une liste d'AudioTextPair
    représentant des segments consécutifs du même enregistrement.

    À chaque appel, sélectionne aléatoirement le pattern répétition ou continuation
    avec une probabilité égale (partage 50/50, selon la Section 3.1 du papier).
    """

    def __init__(
        self,
        sequences: List[List[AudioTextPair]],
        tokenizer,
        config: VoxtralConfig,
        repeat_ratio: float = 0.5,
        max_continuation_segments: int = 8,
    ):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.config = config
        self.repeat_ratio = repeat_ratio
        self.max_segs = max_continuation_segments

        # IDs des tokens spéciaux
        self.bos_id = config.bos_token_id
        self.eos_id = config.eos_token_id
        self.repeat_id = config.repeat_token_id
        self.next_id = config.next_token_id

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> PretrainingExample:
        pairs = self.sequences[idx]

        if random.random() < self.repeat_ratio:
            return self._build_repetition_example(pairs)
        else:
            return self._build_continuation_example(pairs)

    def _build_repetition_example(self, pairs: List[AudioTextPair]) -> PretrainingExample:
        """
        Paire unique : <bos> [audio_n] <repeat> [texte_n] <eos>
        La loss porte uniquement sur les tokens texte_n.
        """
        pair = random.choice(pairs)
        text_ids = self.tokenizer.encode(pair.text, add_special_tokens=False)

        # Construction de la séquence de tokens (slot audio = placeholder -1)
        AUDIO_PLACEHOLDER = -1
        tokens = [self.bos_id, AUDIO_PLACEHOLDER, self.repeat_id] + text_ids + [self.eos_id]
        labels = [-100, -100, -100] + text_ids + [self.eos_id]

        input_ids = torch.tensor(tokens, dtype=torch.long)
        label_ids = torch.tensor(labels, dtype=torch.long)

        audio_start = 1   # position du placeholder audio
        audio_end   = 2   # exclusif

        return PretrainingExample(
            input_ids=input_ids,
            labels=label_ids,
            audio_segments=[(pair.audio, audio_start, audio_end)],
            pattern="repeat",
        )

    def _build_continuation_example(self, pairs: List[AudioTextPair]) -> PretrainingExample:
        """
        Entrelacement multi-segments : <bos> [A1] <next> [T2] [A3] <next> [T4] ... <eos>

        Le segment audio A_n est suivi du TEXTE du segment suivant T_{n+1}.
        Cela force le modèle à comprendre la parole via la prédiction contextuelle.
        La loss est calculée sur tous les segments texte.
        """
        # Échantillonne une sous-séquence contiguë
        n = min(len(pairs), self.max_segs)
        start = random.randint(0, len(pairs) - n)
        selected = pairs[start : start + n]

        # Il faut au moins 2 segments pour la continuation
        if len(selected) < 2:
            return self._build_repetition_example(pairs)

        AUDIO_PLACEHOLDER = -1
        tokens = [self.bos_id]
        labels = [-100]
        audio_segments: List[Tuple[torch.Tensor, int, int]] = []

        # Entrelacement : audio_i → texte_{i+1}
        for i in range(0, len(selected) - 1, 2):
            audio_pair = selected[i]
            text_pair  = selected[i + 1]
            text_ids = self.tokenizer.encode(text_pair.text, add_special_tokens=False)

            audio_pos_start = len(tokens)
            tokens.append(AUDIO_PLACEHOLDER)
            audio_pos_end = len(tokens)
            labels.append(-100)

            tokens.append(self.next_id)
            labels.append(-100)

            tokens.extend(text_ids)
            labels.extend(text_ids)

            audio_segments.append((audio_pair.audio, audio_pos_start, audio_pos_end))

        tokens.append(self.eos_id)
        labels.append(self.eos_id)

        return PretrainingExample(
            input_ids=torch.tensor(tokens, dtype=torch.long),
            labels=torch.tensor(labels, dtype=torch.long),
            audio_segments=audio_segments,
            pattern="continuation",
        )


# ---------------------------------------------------------------------------
# Fonction de collation
# ---------------------------------------------------------------------------

def pretrain_collate_fn(
    examples: List[PretrainingExample],
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    Padde un batch de PretrainingExample à la même longueur.
    Les tenseurs audio sont conservés dans une liste (longueur variable).
    """
    max_len = max(ex.input_ids.shape[0] for ex in examples)

    input_ids_batch = []
    labels_batch    = []
    attention_masks = []
    audio_info_batch = []

    for ex in examples:
        T = ex.input_ids.shape[0]
        pad_len = max_len - T

        input_ids_batch.append(
            torch.cat([ex.input_ids, torch.full((pad_len,), pad_token_id)])
        )
        labels_batch.append(
            torch.cat([ex.labels, torch.full((pad_len,), -100)])
        )
        attention_masks.append(
            torch.cat([torch.ones(T), torch.zeros(pad_len)])
        )
        audio_info_batch.append(ex.audio_segments)

    return {
        "input_ids":      torch.stack(input_ids_batch),
        "labels":         torch.stack(labels_batch),
        "attention_mask": torch.stack(attention_masks),
        "audio_info":     audio_info_batch,   # liste de listes — traitée dans le trainer
    }


# ---------------------------------------------------------------------------
# Configuration du pré-entraînement
# ---------------------------------------------------------------------------

@dataclass
class PretrainingConfig:
    # Phase 1 : préchauffage de l'adaptateur (encodeur + décodeur gelés)
    warmup_steps: int = 5_000
    warmup_lr: float = 1e-4

    # Phase 2 : entraînement complet du modèle
    total_steps: int = 500_000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    gradient_clip: float = 1.0

    # Données
    batch_size: int = 32
    repeat_ratio: float = 0.5
    text_data_ratio: float = 0.1   # fraction de batchs texte seul (préserve les capacités texte)

    # Optimiseur
    betas: Tuple[float, float] = (0.9, 0.95)
    warmup_cosine_steps: int = 2_000

    # Journalisation
    log_every: int = 50
    eval_every: int = 1_000
    save_every: int = 5_000
    output_dir: str = "checkpoints/pretrain"


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class VoxtralPretrainer:
    """
    Gère le calendrier de pré-entraînement en deux phases décrit dans le papier.

    Phase 1 (préchauffage de l'adaptateur) :
      - Poids encodeur : gelés
      - Poids décodeur : gelés
      - Poids adaptateur : entraînables uniquement
      Bénéfique pour la compréhension de la parole, neutre pour l'ASR.

    Phase 2 (entraînement conjoint) :
      - Tous les poids entraînables
      - Données texte mélangées pour préserver les capacités texte
    """

    def __init__(
        self,
        model: Voxtral,
        train_dataset: VoxtralPretrainDataset,
        config: PretrainingConfig,
        device: torch.device,
    ):
        self.model  = model.to(device)
        self.config = config
        self.device = device

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=lambda b: pretrain_collate_fn(b, model.config.pad_token_id),
            num_workers=4,
            pin_memory=True,
        )

        # Optimiseur phase 1 : uniquement les paramètres de l'adaptateur
        self.warmup_optimizer = torch.optim.AdamW(
            model.adapter.parameters(),
            lr=config.warmup_lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )

        # Optimiseur phase 2 : tous les paramètres
        self.main_optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )

        self.step = 0

    def _set_phase(self, phase: int):
        """Bascule entre le préchauffage (phase=1) et l'entraînement complet (phase=2)."""
        if phase == 1:
            for p in self.model.audio_encoder.parameters():
                p.requires_grad = False
            for p in self.model.decoder.parameters():
                p.requires_grad = False
            for p in self.model.adapter.parameters():
                p.requires_grad = True
        else:
            for p in self.model.parameters():
                p.requires_grad = True

    def _process_batch(self, batch: Dict) -> torch.Tensor:
        """
        Passe avant gérant l'injection des embeddings audio.

        Pour chaque exemple du batch :
          1. Encode chaque segment audio avec l'encodeur + adaptateur
          2. Remplace le placeholder -1 dans input_ids par un marqueur spécial
          3. Passe au décodeur avec audio_embeds et les positions
        """
        input_ids      = batch["input_ids"].to(self.device)
        labels         = batch["labels"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        audio_info     = batch["audio_info"]

        total_loss = torch.tensor(0.0, device=self.device)
        valid_examples = 0

        for i in range(input_ids.shape[0]):
            ex_input_ids = input_ids[i].unsqueeze(0)
            ex_labels    = labels[i].unsqueeze(0)
            ex_mask      = attention_mask[i].unsqueeze(0)
            audio_segs   = audio_info[i]

            # Encode tous les segments audio de cet exemple
            all_audio_embeds = []
            all_audio_positions = []

            for audio, pos_start, pos_end in audio_segs:
                audio = audio.unsqueeze(0).to(self.device)   # (1, T_samples)
                emb = self.model.encode_audio(audio)          # (1, T_audio, H)
                all_audio_embeds.append(emb)
                all_audio_positions.append((pos_start, pos_end))

            # Par simplicité : utilise le premier segment audio (entrelacement complet en production)
            if all_audio_embeds:
                audio_embeds = all_audio_embeds[0]
                # Supprime le placeholder audio dans input_ids
                mask_placeholder = ex_input_ids != -1
                ex_input_ids = ex_input_ids.masked_fill(~mask_placeholder, 0)
            else:
                audio_embeds = None

            out = self.model(
                audio_embeds=audio_embeds,
                input_ids=ex_input_ids,
                attention_mask=ex_mask,
                labels=ex_labels,
            )

            if out["loss"] is not None:
                total_loss = total_loss + out["loss"]
                valid_examples += 1

        return total_loss / max(valid_examples, 1)

    def train(self):
        self.model.train()

        # === Phase 1 : préchauffage de l'adaptateur ===
        self._set_phase(1)
        print(f"[Pretrain] Phase 1 — préchauffage adaptateur ({self.config.warmup_steps} steps)")

        for batch in self._infinite_loader():
            if self.step >= self.config.warmup_steps:
                break
            loss = self._process_batch(batch)
            self.warmup_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.adapter.parameters(), self.config.gradient_clip)
            self.warmup_optimizer.step()

            self._log(loss, phase=1)
            self.step += 1

        # === Phase 2 : entraînement conjoint complet ===
        self._set_phase(2)
        print(f"[Pretrain] Phase 2 — entraînement complet ({self.config.total_steps} steps)")
        scheduler = self._cosine_scheduler()

        for batch in self._infinite_loader():
            if self.step >= self.config.warmup_steps + self.config.total_steps:
                break

            loss = self._process_batch(batch)
            self.main_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            self.main_optimizer.step()
            scheduler.step()

            self._log(loss, phase=2)
            self._maybe_save()
            self.step += 1

        print("[Pretrain] Terminé.")

    def _cosine_scheduler(self):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            self.main_optimizer,
            T_max=self.config.total_steps,
            eta_min=self.config.learning_rate * 0.1,
        )

    def _infinite_loader(self):
        while True:
            yield from self.train_loader

    def _log(self, loss: torch.Tensor, phase: int):
        if self.step % self.config.log_every == 0:
            print(f"[Step {self.step}] phase={phase}  loss={loss.item():.4f}")

    def _maybe_save(self):
        if self.step % self.config.save_every == 0:
            path = f"{self.config.output_dir}/step_{self.step}.pt"
            torch.save(self.model.state_dict(), path)
            print(f"[Pretrain] Checkpoint sauvegardé → {path}")
