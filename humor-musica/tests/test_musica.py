import unittest
import tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from app import MainWindow

from reconhecimento_facial.musica import MusicController


class EmotionAverageTests(unittest.TestCase):
    """Verifica seleção de faixas, médias emocionais e confirmação ao fim da música."""

    def test_random_track_is_selected_from_project_emotion_playlist(self):
        """Confirma que uma faixa aleatória é escolhida na pasta da emoção correta."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            music_dir = Path(temporary_directory)
            emotion_dir = music_dir / "feliz"
            emotion_dir.mkdir()
            first_track = emotion_dir / "faixa-1.mp3"
            second_track = emotion_dir / "faixa-2.mp3"
            first_track.touch()
            second_track.touch()
            controller = MusicController(music_dir)
            process = SimpleNamespace(poll=lambda: None)

            with patch("reconhecimento_facial.musica.random.choice", return_value=second_track) as choose:
                with patch("reconhecimento_facial.musica.subprocess.Popen", return_value=process):
                    selected = controller.play_for_emotion("happy")

            self.assertEqual(selected, second_track)
            choose.assert_called_once()
            self.assertEqual(set(choose.call_args.args[0]), {first_track, second_track})

    def test_average_uses_all_one_second_samples(self):
        """Confirma que a média inclui todas as amostras e identifica a emoção dominante."""
        samples = [
            {"happy": 80.0, "sad": 20.0},
            {"happy": 20.0, "sad": 80.0},
            {"happy": 60.0, "sad": 40.0},
        ]

        averages = MusicController.average(samples)

        self.assertEqual(averages, {"happy": 160.0 / 3, "sad": 140.0 / 3})
        self.assertEqual(max(averages, key=averages.get), "happy")

    def test_average_returns_none_without_samples(self):
        """Confirma que uma lista vazia não produz média emocional."""
        self.assertIsNone(MusicController.average([]))

    def test_track_end_uses_dominant_average_and_requests_identity_confirmation(self):
        """Confirma que o fim da faixa seleciona a emoção média e revalida a identidade."""
        music = SimpleNamespace(
            samples=[{"happy": 70.0, "sad": 30.0}, {"happy": 20.0, "sad": 80.0}],
            average=MusicController.average,
        )
        identity_requests = []
        window = SimpleNamespace(
            music=music,
            track_end_pending=True,
            pending_track_emotion=None,
            last_identity_check=0.0,
            recognition_enabled=True,
            embeddings=object(),
            track_end_time=0.0,
            threshold_spin=SimpleNamespace(value=lambda: 0.5),
            submit_identity_scan=lambda *args: identity_requests.append(args),
        )
        detections = [{"crop": object(), "box": (1, 2, 3, 4)}]
        frame = object()

        MainWindow.finalize_track(window, 12.0, detections, frame)

        self.assertEqual(window.pending_track_emotion, "sad")
        self.assertFalse(window.track_end_pending)
        self.assertEqual(music.samples, [])
        self.assertEqual(identity_requests[0], (detections, frame, 12.0, 0.5, False))

    def test_track_end_without_person_does_not_request_next_track(self):
        """Confirma que nenhuma faixa seguinte é solicitada sem pessoa detectada."""
        music = SimpleNamespace(
            samples=[{"happy": 100.0}],
            average=MusicController.average,
        )
        identity_requests = []
        window = SimpleNamespace(
            music=music,
            track_end_pending=True,
            pending_track_emotion=None,
            last_identity_check=0.0,
            recognition_enabled=True,
            embeddings=object(),
            status=SimpleNamespace(setText=lambda message: None),
        )

        MainWindow.finalize_track(window, 12.0, [], object())

        self.assertIsNone(window.pending_track_emotion)
        self.assertEqual(identity_requests, [])
        self.assertEqual(music.samples, [])


if __name__ == "__main__":
    unittest.main()