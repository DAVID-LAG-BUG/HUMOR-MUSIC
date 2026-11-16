from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import configuracoes as cfg


def profile_exists() -> bool:
    return cfg.METADATA_FILE.exists() and cfg.EMBEDDINGS_FILE.exists()


def load_profile():
    if not profile_exists():
        return None, None
    metadata = json.loads(cfg.METADATA_FILE.read_text(encoding="utf-8"))
    with np.load(cfg.EMBEDDINGS_FILE) as data:
        embeddings = data["embeddings"].astype(np.float32)
    return metadata, embeddings


def save_profile(name: str, photos_by_pose: dict, embeddings_by_pose: dict):
    # Substituir o perfil anterior integralmente evita fotografias órfãs de um cadastro antigo.
    if cfg.PROFILE_DIR.exists():
        import shutil
        shutil.rmtree(cfg.PROFILE_DIR)
    cfg.PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    all_embeddings = []
    counts = {}
    for pose, photos in photos_by_pose.items():
        folder = cfg.PHOTOS_DIR / pose
        folder.mkdir(parents=True, exist_ok=True)
        counts[pose] = len(photos)
        for index, image in enumerate(photos, start=1):
            import cv2
            path = folder / f"{index:03d}.jpg"
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Não foi possível salvar {path}")
        all_embeddings.extend(embeddings_by_pose.get(pose, []))
    if not all_embeddings:
        raise ValueError("O cadastro não contém embeddings.")
    np.savez_compressed(cfg.EMBEDDINGS_FILE, embeddings=np.asarray(all_embeddings, dtype=np.float32))
    metadata = {
        "nome": name.strip() or "Pessoa cadastrada",
        "criado_em": datetime.now(timezone.utc).isoformat(),
        "modelo_reconhecimento": "ArcFace",
        "detector": "YuNet",
        "capturas_por_posicao": counts,
        "total_fotografias": sum(counts.values()),
    }
    cfg.METADATA_FILE.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def delete_profile():
    import shutil
    if cfg.PROFILE_DIR.exists():
        shutil.rmtree(cfg.PROFILE_DIR)
