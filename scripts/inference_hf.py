"""
Inférence avec les VRAIS poids Voxtral depuis HuggingFace.

Ce script utilise directement la librairie `transformers` de HuggingFace,
qui contient déjà le code officiel de Mistral pour Voxtral.

Notre code dans voxtral/model/ est une réimplémentation pédagogique ;
pour l'inférence en production, on utilise ce script.

Usage :
    python scripts/inference_hf.py --audio fichier.wav
    python scripts/inference_hf.py --audio fichier.wav --tache qa --question "De quoi parle cet audio ?"
    python scripts/inference_hf.py --audio fichier.wav --modele small  # utilise Voxtral Small 24B
"""

import argparse
import torch
import torchaudio

# ─────────────────────────────────────────────────────────────
# Choix du modèle
# ─────────────────────────────────────────────────────────────
MODELES = {
    "mini":  "mistralai/Voxtral-Mini-3B-2507",   # ~6 Go VRAM / ~3 Go RAM CPU
    "small": "mistralai/Voxtral-Small-24B-2507",  # ~50 Go VRAM (nécessite GPU)
}


def charger_audio(chemin: str, sr_cible: int = 16_000) -> torch.Tensor:
    """Charge un fichier audio et le resample à 16 kHz mono."""
    forme_onde, sr = torchaudio.load(chemin)
    if sr != sr_cible:
        forme_onde = torchaudio.functional.resample(forme_onde, sr, sr_cible)
    if forme_onde.shape[0] > 1:
        forme_onde = forme_onde.mean(dim=0, keepdim=True)
    return forme_onde.squeeze(0)  # (T,)


def main():
    parser = argparse.ArgumentParser(description="Inférence Voxtral via HuggingFace")
    parser.add_argument("--audio",    required=True,         help="Chemin vers le fichier audio (.wav, .mp3, .flac)")
    parser.add_argument("--modele",   default="mini",        choices=["mini", "small"], help="Taille du modèle")
    parser.add_argument("--tache",    default="transcription", choices=["transcription", "qa"], help="Tâche à effectuer")
    parser.add_argument("--question", default=None,          help="Question sur l'audio (si tache=qa)")
    parser.add_argument("--max_tokens", type=int, default=512)
    args = parser.parse_args()

    # ── Vérification des dépendances ──────────────────────────
    try:
        from transformers import VoxtralProcessor, VoxtralForConditionalGeneration
    except ImportError:
        print("❌ Le paquet 'transformers' n'est pas installé ou trop ancien.")
        print("   Lance : pip install -U transformers")
        return

    nom_modele = MODELES[args.modele]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Modèle  : {nom_modele}")
    print(f"Appareil: {device}")
    print(f"Tâche   : {args.tache}")
    print()

    # ── Chargement du modèle (téléchargement automatique) ────
    print("Chargement du modèle... (première fois : téléchargement ~6 Go pour Mini)")
    processor = VoxtralProcessor.from_pretrained(nom_modele)
    modele = VoxtralForConditionalGeneration.from_pretrained(
        nom_modele,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto",
    )
    modele.eval()
    print("Modèle chargé ✓\n")

    # ── Chargement de l'audio ─────────────────────────────────
    print(f"Audio   : {args.audio}")
    audio = charger_audio(args.audio)
    duree = audio.shape[0] / 16_000
    print(f"Durée   : {duree:.1f}s\n")

    # ── Construction du prompt ────────────────────────────────
    if args.tache == "transcription":
        messages = [
            {"role": "user", "content": [
                {"type": "audio", "audio": audio.numpy()},
                {"type": "text",  "text": "Transcris cet audio."},
            ]}
        ]
    else:
        question = args.question or "De quoi parle cet audio ?"
        messages = [
            {"role": "user", "content": [
                {"type": "audio", "audio": audio.numpy()},
                {"type": "text",  "text": question},
            ]}
        ]

    # ── Tokenisation ──────────────────────────────────────────
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        sampling_rate=16_000,
    ).to(device)

    # ── Génération ────────────────────────────────────────────
    print("Génération en cours...")
    with torch.no_grad():
        tokens_generes = modele.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            do_sample=False,
        )

    # Décode uniquement les nouveaux tokens (pas le prompt)
    nouveaux_tokens = tokens_generes[:, inputs["input_ids"].shape[1]:]
    reponse = processor.decode(nouveaux_tokens[0], skip_special_tokens=True)

    print("\n" + "=" * 50)
    print(f"{'Transcription' if args.tache == 'transcription' else 'Réponse'} :")
    print("=" * 50)
    print(reponse)


if __name__ == "__main__":
    main()
