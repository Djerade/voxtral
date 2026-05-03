"""
Script d'inférence rapide — transcrit un fichier audio avec Voxtral.

Usage :
    python scripts/transcribe.py --audio chemin/vers/audio.wav --checkpoint chemin/vers/modele.pt
    python scripts/transcribe.py --audio chemin/vers/audio.wav  # utilise les poids HuggingFace
"""

import argparse
import torch
import torchaudio

from voxtral.model.voxtral import Voxtral, VOXTRAL_MINI_CONFIG, VOXTRAL_SMALL_CONFIG


def load_audio(path: str, target_sr: int = 16_000) -> torch.Tensor:
    waveform, sr = torchaudio.load(path)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze(0)  # (T,)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model_size", default="mini", choices=["mini", "small"])
    parser.add_argument("--tokenizer", default="mistralai/Ministral-3B-Instruct-2410")
    parser.add_argument("--max_tokens", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Construction du modèle
    model_cfg = VOXTRAL_MINI_CONFIG if args.model_size == "mini" else VOXTRAL_SMALL_CONFIG
    model = Voxtral(model_cfg).to(device)
    model.eval()

    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"Checkpoint chargé : {args.checkpoint}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer.add_tokens(["<repeat>", "<next>", "<transcribe>"])

    audio = load_audio(args.audio).unsqueeze(0).to(device)  # (1, T)
    print(f"Durée audio : {audio.shape[-1] / 16000:.1f}s")

    with torch.no_grad():
        transcriptions = model.transcribe(audio, tokenizer, max_new_tokens=args.max_tokens)

    print("\n=== Transcription ===")
    print(transcriptions[0])


if __name__ == "__main__":
    main()
