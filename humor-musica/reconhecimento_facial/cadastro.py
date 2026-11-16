from __future__ import annotations

import cv2
import numpy as np

from . import configuracoes as cfg

POSE_INSTRUCTIONS = {
    "frontal": "Olhe diretamente para a câmera",
    "esquerda": "Vire a cabeça para a sua esquerda",
    "direita": "Vire a cabeça para a sua direita",
    "cima": "Incline a cabeça para cima",
    "baixo": "Incline a cabeça para baixo",
}


def pose_matches(pose_name, yaw, pitch):
    # Os sinais de yaw/pitch dependem da câmera/modelo; limiares tolerantes são ajustáveis.
    if pose_name == "frontal":
        return abs(yaw) <= 12 and abs(pitch) <= 12
    if pose_name == "esquerda":
        return yaw <= -15
    if pose_name == "direita":
        return yaw >= 15
    if pose_name == "cima":
        return pitch <= -12
    if pose_name == "baixo":
        return pitch >= 12
    return False


def image_quality_ok(crop):
    if crop is None or crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= 45.0
