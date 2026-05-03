"""
Tests unitaires et d'intégration pour l'architecture Voxtral.

Ces tests vérifient les formes de tenseurs et les passes avant
sans nécessiter de GPU ni de poids pré-entraînés.

Usage :
    python -m pytest tests/ -v
    python tests/test_model.py          # sans pytest
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import unittest

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_audio(batch=1, seconds=5, sr=16_000) -> torch.Tensor:
    """Génère une forme d'onde aléatoire (B, T_samples)."""
    return torch.randn(batch, seconds * sr)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Spectrogramme log-Mel
# ──────────────────────────────────────────────────────────────────────────────

class TestLogMelSpectrogram(unittest.TestCase):

    def test_sortie_forme(self):
        """Vérifie que log_mel_spectrogram produit la bonne forme."""
        from voxtral.model.audio_encoder import log_mel_spectrogram, N_MEL_BINS
        audio = make_audio(batch=2, seconds=3)
        mel = log_mel_spectrogram(audio)
        self.assertEqual(mel.shape[0], 2)
        self.assertEqual(mel.shape[1], N_MEL_BINS)
        self.assertGreater(mel.shape[2], 0)
        print(f"  ✓ log-Mel : {tuple(audio.shape)} → {tuple(mel.shape)}")

    def test_mono_non_batch(self):
        """Fonctionne avec un tenseur 1-D non batché."""
        from voxtral.model.audio_encoder import log_mel_spectrogram
        audio = torch.randn(16000 * 2)   # 2s, sans dimension batch
        mel = log_mel_spectrogram(audio)
        self.assertEqual(mel.dim(), 3)
        print(f"  ✓ log-Mel mono : {tuple(audio.shape)} → {tuple(mel.shape)}")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Encodeur audio
# ──────────────────────────────────────────────────────────────────────────────

class TestAudioEncoder(unittest.TestCase):

    def setUp(self):
        """Encodeur petit pour les tests (réduit la mémoire et le temps)."""
        from voxtral.model.audio_encoder import VoxtralAudioEncoder
        self.encoder = VoxtralAudioEncoder(
            n_mels=128,
            d_model=64,    # petit pour les tests
            n_heads=4,
            n_layers=2,
            ffn_dim=128,
        )
        self.encoder.eval()

    def test_audio_court(self):
        """Audio < 30s : doit être paddé à 30s et donner 1 chunk."""
        audio = make_audio(batch=1, seconds=5)
        with torch.no_grad():
            out = self.encoder(audio)
        # 1 chunk de 30s à 50 Hz → 1500 frames
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out.shape[1], 1500)
        self.assertEqual(out.shape[2], 64)
        print(f"  ✓ Encodeur audio court (5s) : {tuple(out.shape)}")

    def test_audio_long(self):
        """Audio > 30s : traitement multi-chunks, concaténation."""
        audio = make_audio(batch=1, seconds=65)  # 3 chunks (30 + 30 + 10 → padded à 90s)
        with torch.no_grad():
            out = self.encoder(audio)
        # 3 chunks × 1500 frames = 4500
        self.assertEqual(out.shape[1], 4500)
        print(f"  ✓ Encodeur audio long (65s) : {tuple(out.shape)}")

    def test_batch(self):
        """Fonctionne avec un batch de taille > 1."""
        audio = make_audio(batch=3, seconds=10)
        with torch.no_grad():
            out = self.encoder(audio)
        self.assertEqual(out.shape[0], 3)
        print(f"  ✓ Encodeur batch=3 : {tuple(out.shape)}")


# ──────────────────────────────────────────────────────────────────────────────
# 3. Adaptateur
# ──────────────────────────────────────────────────────────────────────────────

class TestAdapter(unittest.TestCase):

    def setUp(self):
        from voxtral.model.adapter import AudioLanguageAdapter
        self.adapter = AudioLanguageAdapter(
            encoder_dim=64,
            decoder_dim=128,
            downsample_factor=4,
        )
        self.adapter.eval()

    def test_downsampling(self):
        """Vérifie la réduction temporelle par 4."""
        x = torch.randn(2, 1500, 64)   # (B, T_50hz, encoder_dim)
        with torch.no_grad():
            out = self.adapter(x)
        self.assertEqual(out.shape, (2, 375, 128))  # T/4 = 375
        print(f"  ✓ Adaptateur : {tuple(x.shape)} → {tuple(out.shape)}")

    def test_troncature_multiple(self):
        """Si T n'est pas un multiple de 4, tronque sans erreur."""
        x = torch.randn(1, 1501, 64)   # T = 1501, non multiple de 4
        with torch.no_grad():
            out = self.adapter(x)
        self.assertEqual(out.shape[1], 375)  # floor(1501/4) = 375
        print(f"  ✓ Adaptateur troncature : T=1501 → {out.shape[1]} frames")


# ──────────────────────────────────────────────────────────────────────────────
# 4. Décodeur
# ──────────────────────────────────────────────────────────────────────────────

class TestDecoder(unittest.TestCase):

    def setUp(self):
        from voxtral.model.decoder import VoxtralDecoder, VoxtralConfig
        # Config minimale pour les tests
        self.config = VoxtralConfig(
            vocab_size=256,
            hidden_size=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            ffn_hidden_size=128,
            max_position_embeddings=512,
        )
        self.decoder = VoxtralDecoder(self.config)
        self.decoder.eval()

    def test_texte_seul(self):
        """Passe avant avec tokens texte uniquement."""
        input_ids = torch.randint(0, 256, (2, 20))
        with torch.no_grad():
            logits, loss, _ = self.decoder(input_ids=input_ids)
        self.assertEqual(logits.shape, (2, 20, 256))
        self.assertIsNone(loss)
        print(f"  ✓ Décodeur texte seul : logits {tuple(logits.shape)}")

    def test_audio_seul(self):
        """Passe avant avec embeddings audio uniquement."""
        audio_embeds = torch.randn(2, 30, 64)
        with torch.no_grad():
            logits, loss, _ = self.decoder(audio_embeds=audio_embeds)
        self.assertEqual(logits.shape, (2, 30, 256))
        print(f"  ✓ Décodeur audio seul : logits {tuple(logits.shape)}")

    def test_multimodal_avec_loss(self):
        """Passe avant multimodale avec calcul de loss."""
        audio_embeds = torch.randn(2, 10, 64)
        input_ids = torch.randint(0, 256, (2, 15))
        labels = torch.randint(0, 256, (2, 25))
        labels[:, :10] = -100   # ignore la partie audio
        with torch.no_grad():
            logits, loss, _ = self.decoder(
                audio_embeds=audio_embeds,
                input_ids=input_ids,
                labels=labels,
            )
        self.assertIsNotNone(loss)
        self.assertTrue(loss.item() > 0)
        print(f"  ✓ Décodeur multimodal : loss={loss.item():.4f}")

    def test_generation(self):
        """Génération autoregressivee basique."""
        input_ids = torch.randint(0, 256, (1, 5))
        with torch.no_grad():
            generated = self.decoder.generate(
                input_ids=input_ids,
                max_new_tokens=10,
                temperature=1.0,
                do_sample=True,
                eos_token_id=999,   # impossible → génère max_new_tokens
            )
        self.assertEqual(generated.shape[0], 1)
        self.assertEqual(generated.shape[1], 10)
        print(f"  ✓ Génération : {tuple(generated.shape)}")


# ──────────────────────────────────────────────────────────────────────────────
# 5. Modèle Voxtral complet
# ──────────────────────────────────────────────────────────────────────────────

class TestVoxtralFull(unittest.TestCase):

    def setUp(self):
        from voxtral.model.decoder import VoxtralConfig
        from voxtral.model.voxtral import Voxtral
        # Config minimale — encodeur standard mais décodeur petit
        self.config = VoxtralConfig(
            vocab_size=256,
            hidden_size=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            ffn_hidden_size=128,
            encoder_dim=1280,     # taille réelle de Whisper large-v3
            downsample_factor=4,
            max_position_embeddings=512,
        )
        self.model = Voxtral(self.config)
        self.model.eval()

    def test_encode_audio(self):
        """Pipeline encodeur + adaptateur."""
        audio = make_audio(batch=1, seconds=5)
        with torch.no_grad():
            embeds = self.model.encode_audio(audio)
        # 5s → padded à 30s → 1500 frames à 50Hz → 375 à 12,5Hz
        self.assertEqual(embeds.shape, (1, 375, 64))
        print(f"  ✓ encode_audio (5s) : {tuple(embeds.shape)}")

    def test_forward_complet(self):
        """Passe avant complète audio + texte + loss."""
        audio = make_audio(batch=1, seconds=3)
        input_ids = torch.randint(0, 256, (1, 10))
        # Labels pour les 10 tokens texte + les ~375 frames audio
        audio_embeds = self.model.encode_audio(audio)
        T_total = audio_embeds.shape[1] + input_ids.shape[1]
        labels = torch.full((1, T_total), -100)
        labels[:, -10:] = torch.randint(0, 256, (1, 10))

        with torch.no_grad():
            out = self.model(
                audio=audio,
                input_ids=input_ids,
                labels=labels,
            )
        self.assertIn("logits", out)
        self.assertIn("loss", out)
        self.assertIsNotNone(out["loss"])
        print(f"  ✓ Forward complet : logits {tuple(out['logits'].shape)}, loss={out['loss'].item():.4f}")

    def test_nombre_parametres(self):
        """Affiche le nombre total de paramètres."""
        total = sum(p.numel() for p in self.model.parameters())
        enc   = sum(p.numel() for p in self.model.audio_encoder.parameters())
        adap  = sum(p.numel() for p in self.model.adapter.parameters())
        dec   = sum(p.numel() for p in self.model.decoder.parameters())
        print(f"  ✓ Paramètres totaux : {total/1e6:.1f}M")
        print(f"      encodeur  : {enc/1e6:.1f}M")
        print(f"      adaptateur: {adap/1e6:.1f}M")
        print(f"      décodeur  : {dec/1e6:.1f}M")
        self.assertEqual(enc + adap + dec, total)


# ──────────────────────────────────────────────────────────────────────────────
# 6. Pipeline de données pré-entraînement
# ──────────────────────────────────────────────────────────────────────────────

class TestPretrainDataset(unittest.TestCase):

    def _make_tokenizer(self):
        """Tokenizer factice pour les tests."""
        class FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [ord(c) % 100 for c in text[:10]]
        return FakeTokenizer()

    def setUp(self):
        from voxtral.model.decoder import VoxtralConfig
        from voxtral.training.pretrain import VoxtralPretrainDataset, AudioTextPair
        self.config = VoxtralConfig(vocab_size=256)
        tokenizer = self._make_tokenizer()
        pairs = [
            AudioTextPair(audio=torch.randn(16000 * 5), text=f"Segment {i}.")
            for i in range(6)
        ]
        self.dataset = VoxtralPretrainDataset(
            sequences=[pairs, pairs],
            tokenizer=tokenizer,
            config=self.config,
        )

    def test_longueur(self):
        self.assertEqual(len(self.dataset), 2)
        print(f"  ✓ Dataset pré-entraînement : {len(self.dataset)} séquences")

    def test_exemple_repetition(self):
        """Un exemple de répétition a le bon format."""
        from voxtral.training.pretrain import PretrainingExample
        # Force le pattern répétition
        ex = self.dataset._build_repetition_example(self.dataset.sequences[0])
        self.assertIsInstance(ex, PretrainingExample)
        self.assertEqual(ex.pattern, "repeat")
        self.assertEqual(len(ex.audio_segments), 1)
        # input_ids et labels ont la même longueur
        self.assertEqual(ex.input_ids.shape, ex.labels.shape)
        print(f"  ✓ Exemple répétition : {ex.input_ids.shape[0]} tokens")

    def test_exemple_continuation(self):
        """Un exemple de continuation a le bon format."""
        ex = self.dataset._build_continuation_example(self.dataset.sequences[0])
        self.assertIn(ex.pattern, ["repeat", "continuation"])
        self.assertEqual(ex.input_ids.shape, ex.labels.shape)
        print(f"  ✓ Exemple continuation : {ex.input_ids.shape[0]} tokens, pattern={ex.pattern}")


# ──────────────────────────────────────────────────────────────────────────────
# Point d'entrée
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Tests Voxtral")
    print("=" * 60)
    unittest.main(verbosity=2)
