from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace

from . import configuracoes as cfg

# Modelo 3D genérico correspondente aos cinco pontos retornados pelo YuNet:
# olho esquerdo, olho direito, nariz, canto esquerdo da boca, canto direito.
MODEL_POINTS = np.array([
    (-32.0, -30.0, 30.0),
    (32.0, -30.0, 30.0),
    (0.0, 0.0, 60.0),
    (-25.0, 30.0, 35.0),
    (25.0, 30.0, 35.0),
], dtype=np.float64)


def ensure_yunet_model() -> Path:
    """Garante que o modelo ONNX do YuNet exista localmente, baixando-o se necessário."""
    cfg.YUNET_MODEL.parent.mkdir(parents=True, exist_ok=True)
    if cfg.YUNET_MODEL.exists():
        _validate_yunet_model(cfg.YUNET_MODEL)
        return cfg.YUNET_MODEL

    print("Baixando modelo YuNet para detecção facial (primeira execução)...")
    request = urllib.request.Request(cfg.YUNET_URL, headers={"User-Agent": "Humor-Musica"})
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".yunet-", suffix=".tmp", dir=cfg.YUNET_MODEL.parent
    )
    temporary_path = Path(temporary_name)
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with os.fdopen(descriptor, "wb") as destination:
            with urllib.request.urlopen(request, timeout=60) as response:
                while chunk := response.read(64 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > cfg.MAX_YUNET_MODEL_BYTES:
                        raise ValueError("O arquivo do modelo YuNet excede o tamanho permitido.")
                    digest.update(chunk)
                    destination.write(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        if digest.hexdigest() != cfg.YUNET_SHA256:
            raise ValueError("O hash do modelo YuNet não corresponde ao modelo esperado.")
        os.replace(temporary_path, cfg.YUNET_MODEL)
    finally:
        temporary_path.unlink(missing_ok=True)
    return cfg.YUNET_MODEL


def _validate_yunet_model(model_path: Path) -> None:
    """Rejeita modelos locais vazios, grandes demais ou diferentes do modelo fixado."""
    if not 0 < model_path.stat().st_size <= cfg.MAX_YUNET_MODEL_BYTES:
        raise ValueError("O tamanho do modelo YuNet é inválido.")
    digest = hashlib.sha256()
    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(64 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != cfg.YUNET_SHA256:
        raise ValueError("O hash do modelo YuNet não corresponde ao modelo esperado.")


class FaceEngine:
    """Agrupa detecção facial YuNet e extração, comparação e análise via DeepFace."""

    def __init__(self):
        """Inicializa o detector YuNet e define ArcFace como modelo de identidade."""
        model_path = str(ensure_yunet_model())
        self.detector = cv2.FaceDetectorYN.create(
            model_path, "", (320, 320), 0.75, 0.3, 5000
        )
        self.model_name = "ArcFace"

    def detect(self, frame):
        """Detecta rostos no quadro e retorna caixas, pontos faciais, confiança e recortes."""
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        detections = []
        for face in faces:
            x, y, w, h = [int(round(v)) for v in face[:4]]
            x, y = max(0, x), max(0, y)
            w, h = min(w, width - x), min(h, height - y)
            if w < 40 or h < 40:
                continue
            landmarks = np.asarray(face[4:14], dtype=np.float64).reshape(5, 2)
            detections.append({
                "box": (x, y, w, h),
                "landmarks": landmarks,
                "confidence": float(face[14]),
                "crop": frame[y:y+h, x:x+w].copy(),
            })
        return detections

    @staticmethod
    def estimate_pose(detection, frame_shape):
        """Estima yaw, pitch e roll a partir dos pontos faciais detectados pelo YuNet."""
        height, width = frame_shape[:2]
        landmarks = detection["landmarks"]
        focal = float(width)
        camera = np.array([
            [focal, 0, width / 2],
            [0, focal, height / 2],
            [0, 0, 1],
        ], dtype=np.float64)
        distortion = np.zeros((4, 1), dtype=np.float64)
        ok, rotation, _ = cv2.solvePnP(
            MODEL_POINTS, landmarks, camera, distortion,
            flags=cv2.SOLVEPNP_EPNP
        )
        if not ok:
            return 0.0, 0.0, 0.0
        matrix, _ = cv2.Rodrigues(rotation)
        angles = cv2.RQDecomp3x3(matrix)[0]
        pitch, yaw, roll = [float(v) for v in angles]
        return yaw, pitch, roll

    def embedding(self, face_crop):
        """Gera e normaliza o embedding ArcFace de um recorte facial em BGR."""
        if face_crop is None or face_crop.size == 0:
            raise ValueError("Recorte facial vazio.")
        rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        result = DeepFace.represent(
            img_path=rgb,
            model_name=self.model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
        )
        if not result:
            raise ValueError("Não foi possível gerar a representação facial.")
        vector = np.asarray(result[0]["embedding"], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            raise ValueError("Embedding inválido.")
        return vector / norm

    @staticmethod
    def cosine_distance(a, b):
        """Calcula a distância cosseno entre dois vetores, tratando vetores nulos."""
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 1.0
        return float(1.0 - np.dot(a, b) / denom)

    def identify(self, face_crop, enrolled_embeddings, threshold):
        """Compara um rosto com embeddings cadastrados e retorna aceitação e menor distância."""
        candidate = self.embedding(face_crop)
        distances = [self.cosine_distance(candidate, saved) for saved in enrolled_embeddings]
        best = min(distances) if distances else 1.0
        return best <= threshold, best

    def analyze_emotion(self, face_crop):
        """Estima as probabilidades das emoções para um recorte facial em BGR."""
        rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        result = DeepFace.analyze(
            img_path=rgb,
            actions=["emotion"],
            detector_backend="skip",
            enforce_detection=False,
            silent=True,
        )
        if not result:
            return None
        item = result[0] if isinstance(result, list) else result
        emotions = item.get("emotion")
        if not emotions:
            return None
        return {key: float(value) for key, value in emotions.items()}
