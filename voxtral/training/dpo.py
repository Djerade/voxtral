"""
DPO en ligne — Alignement par Préférences (Section 3.3).

Le papier utilise à la fois le DPO hors ligne et le DPO en ligne,
la variante en ligne s'avérant plus efficace pour Mini et Small.

Algorithme (par étape d'entraînement) :
  1. Échantillonner deux réponses candidates depuis la POLITIQUE COURANTE (T=0,5)
  2. Classer les deux réponses avec un MODÈLE DE RÉCOMPENSE TEXTUEL
     (l'audio est remplacé par sa transcription pour le modèle de récompense)
  3. Utiliser la loss DPO pour pousser la politique vers la réponse préférée

Insight clé du papier :
  - Le modèle de récompense ne voit que la transcription textuelle, pas l'audio brut
  - Suffisant car il peut capturer la sémantique, le style et la cohérence factuelle
    — des attributs qui se transfèrent à la qualité du texte généré

Loss DPO (Rafailov et al., 2024) :
  L_DPO(π_θ; π_ref) = -E[log σ(β * (log π_θ(y_w|x) - log π_ref(y_w|x))
                                - β * (log π_θ(y_l|x) - log π_ref(y_l|x)))]

  où y_w = préféré (gagnant), y_l = non préféré (perdant), β = température

Pour le DPO en ligne, π_ref = π_θ au DÉBUT de chaque étape de mise à jour (ou checkpoint gelé).
Le papier utilise l'infrastructure de Magistral pour l'échantillonnage + la récompense.
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Callable

from voxtral.model.voxtral import Voxtral


# ---------------------------------------------------------------------------
# Structures de données
# ---------------------------------------------------------------------------

@dataclass
class DPOExample:
    """
    Une paire de préférences : une entrée audio, deux réponses candidates.

    En DPO en ligne, choisi/rejeté sont générés à la volée.
    En DPO hors ligne, ils proviennent d'un dataset de préférences pré-construit.
    """
    audio: torch.Tensor           # (T_samples,) à 16 kHz
    prompt_ids: torch.Tensor      # prompt tokenisé (question ou <transcribe>)
    chosen_ids: torch.Tensor      # IDs de tokens de la réponse préférée
    rejected_ids: torch.Tensor    # IDs de tokens de la réponse non préférée
    transcription: Optional[str] = None  # pour le modèle de récompense (base textuelle)


# ---------------------------------------------------------------------------
# Dataset DPO (hors ligne)
# ---------------------------------------------------------------------------

class DPODataset(Dataset):
    def __init__(self, examples: List[DPOExample]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# ---------------------------------------------------------------------------
# Configuration du DPO
# ---------------------------------------------------------------------------

@dataclass
class DPOConfig:
    beta: float = 0.1              # coefficient de pénalité KL
    learning_rate: float = 5e-7   # bien plus faible qu'en SFT
    weight_decay: float  = 0.0
    gradient_clip: float = 1.0
    batch_size: int      = 8
    num_epochs: int      = 1
    sampling_temperature: float = 0.5  # pour la génération des candidats en ligne

    # DPO en ligne
    online: bool = True
    ref_update_every: int = 100    # fréquence de synchronisation de la politique de référence

    log_every:  int = 10
    save_every: int = 500
    output_dir: str = "checkpoints/dpo"


# ---------------------------------------------------------------------------
# Loss DPO
# ---------------------------------------------------------------------------

def compute_log_probs(
    model: Voxtral,
    audio_embeds: torch.Tensor,
    prompt_ids: torch.Tensor,
    response_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Calcule la somme des log-probabilités de response_ids étant donné (audio, prompt).

    Utilise le teacher-forcing : l'entrée est [prompt | réponse[:-1]], la cible est la réponse.
    Retourne un scalaire (somme des log-probs sur les tokens de réponse).
    """
    # Construction de l'entrée complète : [prompt | réponse] (sauf le dernier token en entrée)
    full_input = torch.cat([prompt_ids, response_ids[:-1]], dim=0).unsqueeze(0).to(device)
    full_label = torch.cat([
        torch.full_like(prompt_ids, -100),  # ignore le prompt
        response_ids,
    ], dim=0).unsqueeze(0).to(device)

    out = model(
        audio_embeds=audio_embeds.to(device),
        input_ids=full_input,
        labels=full_label,
    )
    logits = out["logits"]  # (1, T, V)

    # Calcul des log-probs uniquement sur les tokens de réponse
    T_prompt = prompt_ids.shape[0]
    response_logits = logits[0, T_prompt - 1 : T_prompt - 1 + response_ids.shape[0], :]
    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = log_probs[torch.arange(response_ids.shape[0]), response_ids.to(device)]
    return token_log_probs.sum()


def dpo_loss(
    policy_log_prob_chosen:   torch.Tensor,
    policy_log_prob_rejected: torch.Tensor,
    ref_log_prob_chosen:      torch.Tensor,
    ref_log_prob_rejected:    torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """
    Loss DPO standard (Rafailov et al., 2024).

    L = -log σ(β * [(log π_θ(y_w) - log π_ref(y_w)) - (log π_θ(y_l) - log π_ref(y_l))])
    """
    chosen_ratio   = policy_log_prob_chosen   - ref_log_prob_chosen
    rejected_ratio = policy_log_prob_rejected - ref_log_prob_rejected
    return -F.logsigmoid(beta * (chosen_ratio - rejected_ratio))


# ---------------------------------------------------------------------------
# Trainer DPO en ligne
# ---------------------------------------------------------------------------

class VoxtralOnlineDPOTrainer:
    """
    Trainer DPO en ligne qui génère les réponses candidates à la volée.

    Boucle en ligne par batch :
      1. Pour chaque exemple, générer 2 réponses à T=0,5 avec la politique courante
      2. Scorer les deux réponses avec un modèle de récompense textuel
         (le modèle voit : transcription + question + réponse_candidate)
      3. Assigner choisi/rejeté selon le classement par récompense
      4. Calculer la loss DPO et mettre à jour la politique

    La politique de référence est périodiquement gelée (tous les ref_update_every steps)
    pour servir de baseline stable π_ref.
    """

    def __init__(
        self,
        model: Voxtral,
        reward_fn: Callable[[str, str, str], float],  # (transcription, question, réponse) → score
        train_dataset: Dataset,
        config: DPOConfig,
        device: torch.device,
        tokenizer=None,
    ):
        self.model     = model.to(device)
        self.reward_fn = reward_fn
        self.config    = config
        self.device    = device
        self.tokenizer = tokenizer

        # Politique de référence : copie gelée du modèle SFT initial
        self.ref_model = copy.deepcopy(model).to(device)
        for p in self.ref_model.parameters():
            p.requires_grad = False
        self.ref_model.eval()

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=1,  # la génération en ligne se fait exemple par exemple
            shuffle=True,
        )

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.step = 0

    def _update_reference(self):
        """Synchronise la politique de référence avec les poids de la politique courante."""
        self.ref_model.load_state_dict(self.model.state_dict())
        print(f"  [DPO] Politique de référence mise à jour au step {self.step}")

    def _generate_two_responses(
        self,
        audio_embeds: torch.Tensor,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Échantillonne deux réponses à la température T=0,5 (comme décrit dans le papier)."""
        with torch.no_grad():
            r1 = self.model.decoder.generate(
                input_ids=prompt_ids.unsqueeze(0).to(self.device),
                audio_embeds=audio_embeds,
                max_new_tokens=max_new_tokens,
                temperature=self.config.sampling_temperature,
                do_sample=True,
            )[0]
            r2 = self.model.decoder.generate(
                input_ids=prompt_ids.unsqueeze(0).to(self.device),
                audio_embeds=audio_embeds,
                max_new_tokens=max_new_tokens,
                temperature=self.config.sampling_temperature,
                do_sample=True,
            )[0]
        return r1, r2

    def _rank_with_reward(
        self,
        transcription: str,
        r1_ids: torch.Tensor,
        r2_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Utilise le modèle de récompense pour déterminer choisi/rejeté.
        Le modèle de récompense n'a accès qu'à la transcription (pas à l'audio brut).
        """
        r1_text = self.tokenizer.decode(r1_ids.tolist(), skip_special_tokens=True)
        r2_text = self.tokenizer.decode(r2_ids.tolist(), skip_special_tokens=True)

        score_r1 = self.reward_fn(transcription, "", r1_text)
        score_r2 = self.reward_fn(transcription, "", r2_text)

        if score_r1 >= score_r2:
            return r1_ids, r2_ids
        else:
            return r2_ids, r1_ids

    def _compute_step_loss(
        self,
        audio_embeds: torch.Tensor,
        prompt_ids: torch.Tensor,
        chosen_ids: torch.Tensor,
        rejected_ids: torch.Tensor,
    ) -> torch.Tensor:
        # Log-probs de la politique (avec gradient)
        policy_lp_chosen = compute_log_probs(
            self.model, audio_embeds, prompt_ids, chosen_ids, self.device
        )
        policy_lp_rejected = compute_log_probs(
            self.model, audio_embeds, prompt_ids, rejected_ids, self.device
        )

        # Log-probs de la référence (sans gradient)
        with torch.no_grad():
            ref_lp_chosen = compute_log_probs(
                self.ref_model, audio_embeds, prompt_ids, chosen_ids, self.device
            )
            ref_lp_rejected = compute_log_probs(
                self.ref_model, audio_embeds, prompt_ids, rejected_ids, self.device
            )

        return dpo_loss(
            policy_lp_chosen,
            policy_lp_rejected,
            ref_lp_chosen,
            ref_lp_rejected,
            beta=self.config.beta,
        )

    def train(self):
        self.model.train()

        for epoch in range(self.config.num_epochs):
            print(f"[DPO] Époque {epoch + 1}/{self.config.num_epochs}")

            for batch in self.train_loader:
                # Synchronisation de la référence si nécessaire
                if self.config.online and self.step % self.config.ref_update_every == 0 and self.step > 0:
                    self._update_reference()

                example = batch  # batch_size=1

                audio = example["audio"][0].to(self.device)
                audio_embeds = self.model.encode_audio(audio.unsqueeze(0))
                prompt_ids   = example["prompt_ids"][0]
                transcription = example.get("transcription", [""])[0]

                if self.config.online:
                    # Génère deux réponses à la volée
                    r1_ids, r2_ids = self._generate_two_responses(audio_embeds, prompt_ids)
                    chosen_ids, rejected_ids = self._rank_with_reward(transcription, r1_ids, r2_ids)
                else:
                    chosen_ids   = example["chosen_ids"][0]
                    rejected_ids = example["rejected_ids"][0]

                loss = self._compute_step_loss(audio_embeds, prompt_ids, chosen_ids, rejected_ids)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.optimizer.step()

                if self.step % self.config.log_every == 0:
                    print(f"  [Step {self.step}] dpo_loss={loss.item():.4f}")

                if self.step % self.config.save_every == 0 and self.step > 0:
                    path = f"{self.config.output_dir}/step_{self.step}.pt"
                    torch.save(self.model.state_dict(), path)
                    print(f"  [DPO] Checkpoint → {path}")

                self.step += 1

        print("[DPO] Terminé.")
