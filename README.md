# Voxtral — Réimplémentation depuis le papier

Réimplémentation de **Voxtral Mini** (4,7B) et **Voxtral Small** (24,3B) basée sur le papier :
> *Voxtral* — Mistral AI, arXiv:2507.13264v1, juillet 2025

## Architecture

```
Forme d'onde audio (16 kHz)
        │
        ▼
┌─────────────────────────────┐
│  Encodeur Audio             │  Whisper large-v3 (640M)
│  - log-Mel (128 bins)       │  Fréquence 50 Hz
│  - stem conv (réd. 2x)      │  Traitement par chunks de 30s
│  - 32× attention bidirecl.  │  Enc. positionnels réinitialisés par chunk
└─────────────┬───────────────┘
              │ (B, T_50hz, 1280)
              ▼
┌─────────────────────────────┐
│  Adaptateur Audio-Langage   │  MLP (25M Mini / 52M Small)
│  - sous-échant. temporel 4× │  50 Hz → 12,5 Hz
│  - projection dim décodeur  │  Permet 40 min audio dans 32K ctx
└─────────────┬───────────────┘
              │ (B, T_12.5hz, hidden_size)
              ▼
┌─────────────────────────────┐
│  Décodeur de Langage        │  Backbone Mistral
│  - attention GQA            │  Mini : Ministral 3B
│  - FFN SwiGLU               │  Small : Mistral Small 3.1 24B
│  - RMSNorm + RoPE           │  Fenêtre de contexte 32K
└─────────────────────────────┘
```

## Entraînement (3 phases)

### Phase 1 — Pré-entraînement (Section 3.1)

Deux patterns utilisés en proportion 50/50 :

| Pattern | Format | Booste |
|---|---|---|
| `<repeat>` | `<bos> [audio_n] <repeat> [texte_n] <eos>` | ASR / transcription |
| `<next>` | `<bos> [audio_1] <next> [texte_2] [audio_3] <next> [texte_4] ... <eos>` | Compréhension de la parole |

Préchauffage : geler encodeur + décodeur, entraîner uniquement l'adaptateur.

### Phase 2 — SFT (Section 3.2)

| Tâche | Prompt |
|---|---|
| QA Audio | `<bos> [audio] <next> [question] [réponse] <eos>` |
| Entrée audio seule | `<bos> [audio_question] <next> [réponse] <eos>` |
| Transcription | `<bos> [audio] <transcribe> [texte] <eos>` |

### Phase 3 — DPO en ligne (Section 3.3)

1. Échantillonner 2 réponses à T=0,5 depuis la politique courante
2. Classer avec un modèle de récompense textuel (sur la transcription)
3. Loss DPO avec β=0,1

## Structure

```
voxtral/
├── voxtral/
│   ├── model/
│   │   ├── audio_encoder.py   # Encodeur Whisper + traitement par chunks
│   │   ├── adapter.py         # Sous-échantillonnage temporel MLP
│   │   ├── decoder.py         # Décodeur Mistral (GQA + SwiGLU + RoPE)
│   │   └── voxtral.py         # Assemblage complet du modèle
│   └── training/
│       ├── pretrain.py        # Pipeline pré-entraînement (repeat + continuation)
│       ├── sft.py             # Ajustement fin supervisé
│       └── dpo.py             # Alignement DPO en ligne
├── configs/
│   ├── voxtral_mini.yaml
│   └── voxtral_small.yaml
└── scripts/
    ├── run_pretrain.py        # Point d'entrée pré-entraînement
    └── transcribe.py          # Démo d'inférence rapide
```

## Installation

```bash
pip install -r requirements.txt
```

## Démarrage rapide

```python
import torch
from voxtral import Voxtral, VOXTRAL_MINI_CONFIG

model = Voxtral(VOXTRAL_MINI_CONFIG)

# Transcrire
audio = torch.randn(1, 16000 * 10)  # 10s à 16 kHz
transcription = model.transcribe(audio, tokenizer)

# Répondre à une question sur l'audio
réponse = model.answer(audio, "Quelle langue est parlée ?", tokenizer)
```

## Référence

```
@article{voxtral2025,
  title={Voxtral},
  author={Mistral AI Team},
  journal={arXiv:2507.13264},
  year={2025}
}
```
