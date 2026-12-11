import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reconhecimento_facial import configuracoes as cfg
from reconhecimento_facial.face_engine import ensure_yunet_model


class EnsureYunetModelTests(unittest.TestCase):
    def test_download_is_verified_and_written_atomically(self):
        model_bytes = b"trusted model fixture"
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "yunet.onnx"
            with patch.multiple(
                cfg,
                YUNET_MODEL=model_path,
                YUNET_URL="https://example.invalid/yunet.onnx",
                YUNET_SHA256=hashlib.sha256(model_bytes).hexdigest(),
                MAX_YUNET_MODEL_BYTES=1024,
            ), patch("reconhecimento_facial.face_engine.urllib.request.urlopen", return_value=io.BytesIO(model_bytes)):
                self.assertEqual(ensure_yunet_model(), model_path)

            self.assertEqual(model_path.read_bytes(), model_bytes)
            self.assertEqual(list(Path(temporary_directory).iterdir()), [model_path])

    def test_invalid_hash_does_not_leave_a_model_or_temporary_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "yunet.onnx"
            with patch.multiple(
                cfg,
                YUNET_MODEL=model_path,
                YUNET_URL="https://example.invalid/yunet.onnx",
                YUNET_SHA256="0" * 64,
                MAX_YUNET_MODEL_BYTES=1024,
            ), patch("reconhecimento_facial.face_engine.urllib.request.urlopen", return_value=io.BytesIO(b"invalid")):
                with self.assertRaisesRegex(ValueError, "hash"):
                    ensure_yunet_model()

            self.assertFalse(model_path.exists())
            self.assertEqual(list(Path(temporary_directory).iterdir()), [])

    def test_download_rejects_oversized_content(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "yunet.onnx"
            with patch.multiple(
                cfg,
                YUNET_MODEL=model_path,
                YUNET_URL="https://example.invalid/yunet.onnx",
                YUNET_SHA256=hashlib.sha256(b"too large").hexdigest(),
                MAX_YUNET_MODEL_BYTES=4,
            ), patch("reconhecimento_facial.face_engine.urllib.request.urlopen", return_value=io.BytesIO(b"too large")):
                with self.assertRaisesRegex(ValueError, "excede"):
                    ensure_yunet_model()

            self.assertFalse(model_path.exists())
            self.assertEqual(list(Path(temporary_directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()