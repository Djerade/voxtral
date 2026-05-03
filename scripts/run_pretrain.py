"""
Point d'entrée pour le pré-entraînement Voxtral.

Usage :
    python scripts/run_pretrain.py --config configs/voxtral_mini.yaml --data_dir /chemin/vers/données_audio
"""

import argparse
import os
import yaml
import torch

from voxtral.model.voxtral import Voxtral, VOXTRAL_MINI_CONFIG, VOXTRAL_SMALL_CONFIG
from voxtral.model.decoder import VoxtralConfig
from voxtral.training.pretrain import (
    VoxtralPretrainer,
    VoxtralPretrainDataset,
    PretrainingConfig,
    AudioTextPair,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_data_placeholder(data_dir: str):
    """
    Remplacez cette fonction par votre logique de chargement de données réelle.

    Format attendu : liste de séquences, où chaque séquence est une liste
    d'objets AudioTextPair (segments consécutifs du même enregistrement).

    Le chargeur de données devrait :
      1. Charger les fichiers audio (WAV/FLAC/MP3 à 16 kHz)
      2. Charger les transcriptions correspondantes (SRT, VTT, JSON, etc.)
      3. Segmenter l'audio selon les frontières VAD/diarisation
      4. Retourner une liste de List[AudioTextPair]
    """
    print(f"[Data] Chargement depuis {data_dir} — remplacer par un vrai chargeur")

    # Exemple factice : 2 séquences de 4 paires chacune
    dummy_audio = torch.zeros(16000 * 5)  # 5 secondes de silence
    dummy_pairs = [
        AudioTextPair(audio=dummy_audio, text=f"This is segment {i}.") for i in range(4)
    ]
    return [dummy_pairs, dummy_pairs]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--data_dir", required=True, help="Path to audio data directory")
    parser.add_argument("--model_size", default="mini", choices=["mini", "small"])
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--tokenizer", default="mistralai/Ministral-3B-Instruct-2410",
                        help="HuggingFace tokenizer name")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Config] Device: {device}")

    # Construction du modèle
    model_cfg = VOXTRAL_MINI_CONFIG if args.model_size == "mini" else VOXTRAL_SMALL_CONFIG
    model = Voxtral(model_cfg)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu"))
        print(f"[Config] Resumed from {args.resume}")

    # Chargement du tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # Ajout des tokens spéciaux Voxtral
    special_tokens = ["<repeat>", "<next>", "<transcribe>"]
    tokenizer.add_tokens(special_tokens)

    # Chargement des données
    sequences = load_data_placeholder(args.data_dir)

    # Construction du dataset
    pretrain_cfg_dict = cfg.get("pretrain", {})
    pretrain_cfg = PretrainingConfig(**{k: v for k, v in pretrain_cfg_dict.items() if hasattr(PretrainingConfig, k)})
    os.makedirs(pretrain_cfg.output_dir, exist_ok=True)

    dataset = VoxtralPretrainDataset(
        sequences=sequences,
        tokenizer=tokenizer,
        config=model_cfg,
        repeat_ratio=pretrain_cfg.repeat_ratio,
    )

    # Train
    trainer = VoxtralPretrainer(model, dataset, pretrain_cfg, device)
    trainer.train()


if __name__ == "__main__":
    main()
