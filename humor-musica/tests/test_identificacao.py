import unittest
from types import SimpleNamespace

import numpy as np

from app import MainWindow
from reconhecimento_facial import configuracoes as cfg
from reconhecimento_facial.cadastro import POSE_INSTRUCTIONS, pose_matches


class FakeFaceEngine:
    """Fornece respostas controladas para testar a identificação sem modelos reais."""

    def __init__(self):
        """Inicializa o registro de recortes enviados para análise emocional."""
        self.emotion_crops = []

    def identify(self, crop, embeddings, threshold):
        """Simula uma correspondência com base no valor do primeiro pixel do recorte."""
        matched = bool(crop[0, 0, 0])
        return matched, 0.2 if matched else 0.8

    def analyze_emotion(self, crop):
        """Registra o recorte analisado e retorna uma emoção simulada."""
        self.emotion_crops.append(crop.copy())
        return {"happy": 90.0}


class IdentifyAnyTests(unittest.TestCase):
    """Verifica que apenas o rosto reconhecido recebe análise emocional."""

    def setUp(self):
        """Prepara mecanismo facial simulado, embeddings e quadro de teste."""
        self.engine = FakeFaceEngine()
        self.window = SimpleNamespace(
            engine=self.engine,
            embeddings=np.ones((1, 3)),
            profile_id="perfil_teste",
        )
        self.frame = np.zeros((8, 8, 3), dtype=np.uint8)

    def test_only_matched_face_is_returned_and_analyzed(self):
        """Confirma que o rosto correspondente é retornado e analisado uma vez."""
        unknown_crop = np.zeros((2, 2, 3), dtype=np.uint8)
        enrolled_crop = np.ones((2, 2, 3), dtype=np.uint8)
        result = MainWindow.identify_any(
            self.window,
            [unknown_crop, enrolled_crop],
            [(1, 1, 2, 2), (4, 4, 2, 2)],
            self.frame,
            10.0,
            0.5,
            True,
            self.window.embeddings,
            self.window.profile_id,
            True,
        )

        self.assertEqual(result[0], (4, 4, 2, 2))
        np.testing.assert_array_equal(result[1], enrolled_crop)
        self.assertEqual(len(self.engine.emotion_crops), 1)
        np.testing.assert_array_equal(self.engine.emotion_crops[0], enrolled_crop)
        self.assertEqual(result[5], "perfil_teste")
        self.assertTrue(result[6])

    def test_unmatched_faces_have_no_box_or_emotion_analysis(self):
        """Confirma que rostos desconhecidos não recebem caixa nem análise emocional."""
        result = MainWindow.identify_any(
            self.window,
            [np.zeros((2, 2, 3), dtype=np.uint8)],
            [(1, 1, 2, 2)],
            self.frame,
            10.0,
            0.5,
            True,
            self.window.embeddings,
            self.window.profile_id,
            True,
        )

        self.assertIsNone(result[0])
        self.assertIsNone(result[1])
        self.assertIsNone(result[2])
        self.assertEqual(result[4], 10.0)
        self.assertEqual(result[5], "perfil_teste")
        self.assertEqual(self.engine.emotion_crops, [])

    def test_end_of_track_scan_skips_emotion_analysis(self):
        """Confirma que a verificação de identidade no fim da faixa não analisa emoções."""
        enrolled_crop = np.ones((2, 2, 3), dtype=np.uint8)
        result = MainWindow.identify_any(
            self.window,
            [enrolled_crop],
            [(2, 2, 2, 2)],
            self.frame,
            12.0,
            0.5,
            False,
            self.window.embeddings,
            self.window.profile_id,
            False,
        )

        self.assertEqual(result[0], (2, 2, 2, 2))
        self.assertIsNone(result[2])
        self.assertEqual(self.engine.emotion_crops, [])
        self.assertFalse(result[6])

    def test_enrollment_has_no_downward_pose(self):
        """Confirma que as poses do cadastro incluem cima, mas não baixo."""
        self.assertEqual(cfg.POSES, ("frontal", "esquerda", "direita", "cima"))
        self.assertNotIn("baixo", POSE_INSTRUCTIONS)
        self.assertFalse(pose_matches("baixo", 0, 20))


if __name__ == "__main__":
    unittest.main()