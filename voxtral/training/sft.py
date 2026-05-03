"""
Ajustement Fin Supervisé — Supervised Fine-Tuning (Section 3.2).

Deux catégories de données de compréhension de la parole :

1. Contexte Audio + Requête Texte
   ────────────────────────────
   Audio long format (jusqu'à ~40 min) avec transcription.
   Un LLM texte (Mistral Large) génère des paires QA, résumés et traductions
   en traitant la transcription comme du contenu audio.
   Types de questions : factuel, needle-in-haystack, raisonnement multi-sauts.

   Format du prompt :
     <bos> [audio_embeds] <next> [question_utilisateur] [réponse_assistant] <eos>

2. Entrée Audio Seule (interaction vocale pure)
   ──────────────────────────────────────────
   L'utilisateur parle l'instruction ; pas de prompt texte.
   Données créées par :
     a) Instructions texte synthétisées par TTS (pour la diversité)
     b) Vraies questions vocales extraites de données ASR (pour la généralisation)

   Format du prompt (avec audio TTS comme question) :
     <bos> [audio_question_embeds] <next> [réponse_assistant] <eos>

3. Mode Transcription  (token <transcribe>)
   ────────────────────────────────────────
   Mode dédié qui élimine totalement le prompt texte.
   Format : <bos> [audio_embeds] <transcribe> [transcription] <eos>

La loss est toujours calculée sur les tokens ASSISTANT uniquement (SFT standard).
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import random

from voxtral.model.voxtral import Voxtral, VoxtralConfig


# ---------------------------------------------------------------------------
# Structures de données
# ---------------------------------------------------------------------------

@dataclass
class SFTExample:
    """
    Un exemple d'entraînement SFT.

    Trois types de tâches :
      "qa"          — contexte audio + question texte → réponse texte
      "audio_only"  — question audio → réponse texte  (pas de prompt texte)
      "transcribe"  — audio → transcription
    """
    task_type: str                    # "qa" | "audio_only" | "transcribe"
    audio: torch.Tensor               # (T_samples,) à 16 kHz
    question: Optional[str] = None    # requête texte (None pour audio_only / transcribe)
    answer: str = ""                  # texte cible
    language: str = "en"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class VoxtralSFTDataset(Dataset):
    """
    Tokenise les exemples SFT dans le format attendu par le modèle.

    Séquences de tokens :
      QA :          <bos> [audio] <next> [question] [réponse] <eos>
      Audio seul :  <bos> [audio_q] <next> [réponse] <eos>
      Transcription : <bos> [audio] <transcribe> [transcription] <eos>
    """

    def __init__(
        self,
        examples: List[SFTExample],
        tokenizer,
        config: VoxtralConfig,
        max_answer_tokens: int = 512,
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.config = config
        self.max_answer_tokens = max_answer_tokens

        self.bos_id        = config.bos_token_id
        self.eos_id        = config.eos_token_id
        self.next_id       = config.next_token_id
        self.transcribe_id = config.transcribe_token_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        ex = self.examples[idx]

        if ex.task_type == "transcribe":
            return self._build_transcribe(ex)
        elif ex.task_type == "audio_only":
            return self._build_audio_only(ex)
        else:
            return self._build_qa(ex)

    def _encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _build_transcribe(self, ex: SFTExample) -> Dict:
        """<bos> [audio] <transcribe> [transcription] <eos>"""
        answer_ids = self._encode(ex.answer)[: self.max_answer_tokens]
        prefix_ids = [self.bos_id, -1, self.transcribe_id]          # -1 = placeholder audio
        labels     = [-100,        -100, -100] + answer_ids + [self.eos_id]
        input_ids  = prefix_ids + answer_ids + [self.eos_id]

        return {
            "input_ids":  torch.tensor(input_ids, dtype=torch.long),
            "labels":     torch.tensor(labels, dtype=torch.long),
            "audio":      ex.audio,
            "audio_pos":  (1, 2),  # placeholder audio en position 1
            "task_type":  ex.task_type,
        }

    def _build_audio_only(self, ex: SFTExample) -> Dict:
        """<bos> [audio_question] <next> [réponse] <eos>"""
        answer_ids = self._encode(ex.answer)[: self.max_answer_tokens]
        prefix_ids = [self.bos_id, -1, self.next_id]
        labels     = [-100,        -100, -100] + answer_ids + [self.eos_id]
        input_ids  = prefix_ids + answer_ids + [self.eos_id]

        return {
            "input_ids":  torch.tensor(input_ids, dtype=torch.long),
            "labels":     torch.tensor(labels, dtype=torch.long),
            "audio":      ex.audio,
            "audio_pos":  (1, 2),
            "task_type":  ex.task_type,
        }

    def _build_qa(self, ex: SFTExample) -> Dict:
        """<bos> [audio] <next> [question] [réponse] <eos>"""
        question_ids = self._encode(ex.question or "") if ex.question else []
        answer_ids   = self._encode(ex.answer)[: self.max_answer_tokens]

        prefix_ids = [self.bos_id, -1, self.next_id] + question_ids
        prefix_labels = [-100] * len(prefix_ids)
        input_ids = prefix_ids + answer_ids + [self.eos_id]
        labels    = prefix_labels + answer_ids + [self.eos_id]

        return {
            "input_ids":  torch.tensor(input_ids, dtype=torch.long),
            "labels":     torch.tensor(labels, dtype=torch.long),
            "audio":      ex.audio,
            "audio_pos":  (1, 2),
            "task_type":  ex.task_type,
        }


def sft_collate_fn(batch: List[Dict], pad_id: int = 0) -> Dict:
    max_len = max(b["input_ids"].shape[0] for b in batch)
    input_ids, labels, masks, audios, audio_positions, task_types = [], [], [], [], [], []

    for b in batch:
        T = b["input_ids"].shape[0]
        pad = max_len - T
        input_ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id)]))
        labels.append(torch.cat([b["labels"], torch.full((pad,), -100)]))
        masks.append(torch.cat([torch.ones(T), torch.zeros(pad)]))
        audios.append(b["audio"])
        audio_positions.append(b["audio_pos"])
        task_types.append(b["task_type"])

    return {
        "input_ids":       torch.stack(input_ids),
        "labels":          torch.stack(labels),
        "attention_mask":  torch.stack(masks),
        "audios":          audios,         # liste de tenseurs (longueur variable)
        "audio_positions": audio_positions,
        "task_types":      task_types,
    }


# ---------------------------------------------------------------------------
# Configuration du SFT
# ---------------------------------------------------------------------------

@dataclass
class SFTConfig:
    learning_rate: float = 2e-5
    weight_decay: float  = 0.05
    gradient_clip: float = 1.0
    batch_size: int      = 16
    num_epochs: int      = 3
    warmup_ratio: float  = 0.03
    betas: Tuple[float, float] = (0.9, 0.95)

    # Ratios de mélange des données (doivent sommer à 1)
    qa_ratio:         float = 0.5
    audio_only_ratio: float = 0.3
    transcribe_ratio: float = 0.2

    log_every:  int = 20
    save_every: int = 1_000
    output_dir: str = "checkpoints/sft"


# ---------------------------------------------------------------------------
# Trainer SFT
# ---------------------------------------------------------------------------

class VoxtralSFTTrainer:
    """
    Trainer SFT standard pour Voxtral.

    Objectif : loss entropie croisée sur les tokens ASSISTANT uniquement.
    Tous les poids encodeur, adaptateur et décodeur sont entraînables.
    """

    def __init__(
        self,
        model: Voxtral,
        train_dataset: VoxtralSFTDataset,
        config: SFTConfig,
        device: torch.device,
        eval_dataset: Optional[VoxtralSFTDataset] = None,
    ):
        self.model  = model.to(device)
        self.config = config
        self.device = device

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=lambda b: sft_collate_fn(b, model.config.pad_token_id),
            num_workers=4,
            pin_memory=True,
        )
        self.eval_loader = (
            DataLoader(eval_dataset, batch_size=config.batch_size,
                       collate_fn=lambda b: sft_collate_fn(b, model.config.pad_token_id))
            if eval_dataset else None
        )

        total_steps = len(self.train_loader) * config.num_epochs
        warmup_steps = int(total_steps * config.warmup_ratio)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
        self.scheduler = self._build_scheduler(total_steps, warmup_steps)
        self.step = 0

    def _build_scheduler(self, total_steps: int, warmup_steps: int):
        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return max(0.1, 0.5 * (1.0 + torch.cos(torch.tensor(3.14159 * progress)).item()))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _process_batch(self, batch: Dict) -> torch.Tensor:
        input_ids      = batch["input_ids"].to(self.device)
        labels         = batch["labels"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)

        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        count = 0

        for i in range(input_ids.shape[0]):
            audio = batch["audios"][i].unsqueeze(0).to(self.device)
            audio_embeds = self.model.encode_audio(audio)

            # Nettoie le placeholder audio dans input_ids
            ex_ids = input_ids[i].unsqueeze(0)
            ex_ids = ex_ids.masked_fill(ex_ids == -1, 0)

            out = self.model(
                audio_embeds=audio_embeds,
                input_ids=ex_ids,
                attention_mask=attention_mask[i].unsqueeze(0),
                labels=labels[i].unsqueeze(0),
            )
            if out["loss"] is not None:
                total_loss = total_loss + out["loss"]
                count += 1

        return total_loss / max(count, 1)

    def train(self):
        self.model.train()

        for epoch in range(self.config.num_epochs):
            print(f"[SFT] Époque {epoch + 1}/{self.config.num_epochs}")
            epoch_loss = 0.0

            for batch in self.train_loader:
                loss = self._process_batch(batch)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.optimizer.step()
                self.scheduler.step()

                epoch_loss += loss.item()

                if self.step % self.config.log_every == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    print(f"  [Step {self.step}] loss={loss.item():.4f}  lr={lr:.2e}")

                if self.step % self.config.save_every == 0 and self.step > 0:
                    self._save(epoch)

                self.step += 1

            avg = epoch_loss / len(self.train_loader)
            print(f"  → Époque {epoch + 1} loss moyenne : {avg:.4f}")

            if self.eval_loader:
                eval_loss = self._evaluate()
                print(f"  → Loss d'évaluation : {eval_loss:.4f}")

        self._save(self.config.num_epochs, final=True)
        print("[SFT] Terminé.")

    @torch.no_grad()
    def _evaluate(self) -> float:
        self.model.eval()
        total, count = 0.0, 0
        for batch in self.eval_loader:
            loss = self._process_batch(batch)
            total += loss.item()
            count += 1
        self.model.train()
        return total / max(count, 1)

    def _save(self, epoch: int, final: bool = False):
        suffix = "final" if final else f"epoch{epoch}_step{self.step}"
        path = f"{self.config.output_dir}/{suffix}.pt"
        torch.save(self.model.state_dict(), path)
        print(f"  [SFT] Checkpoint → {path}")
