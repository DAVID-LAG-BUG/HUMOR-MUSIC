from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import configuracoes as cfg


LEGACY_PROFILE_ID = "__legacy__"


def _secure_directory(directory: Path) -> None:
    """Cria um diretório e restringe seu acesso ao usuário atual em POSIX."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        directory.chmod(0o700)


def _secure_file(file_path: Path) -> None:
    """Restringe arquivos biométricos ao usuário atual em POSIX."""
    if os.name == "posix":
        file_path.chmod(0o600)


def profile_id_for_name(name: str) -> str:
    """Normaliza um nome para uso como identificador seguro de diretório."""
    normalized = unicodedata.normalize("NFKC", name).strip()
    safe_name = "".join(character if character.isalnum() or character in " _-" else "_" for character in normalized)
    safe_name = re.sub(r"\s+", "_", safe_name).strip("._-")
    if not safe_name:
        raise ValueError("Informe um nome válido para o perfil.")
    return safe_name


def _profile_directory(profile_id: str | None = None) -> Path:
    """Resolve o diretório do perfil e rejeita identificadores fora do formato esperado."""
    if profile_id == LEGACY_PROFILE_ID:
        return cfg.PROFILE_DIR
    if profile_id is None:
        raise ValueError("Nenhum perfil foi selecionado.")
    if (
        Path(profile_id).name != profile_id
        or profile_id in {"", ".", ".."}
        or any(not character.isalnum() and character not in "_-" for character in profile_id)
    ):
        raise ValueError("Identificador de perfil inválido.")
    return cfg.PROFILES_DIR / profile_id


def _profile_files(profile_id: str | None = None):
    """Retorna os caminhos de diretório, fotos, embeddings e metadados do perfil."""
    directory = _profile_directory(profile_id)
    if profile_id == LEGACY_PROFILE_ID or profile_id is None:
        return directory, cfg.PHOTOS_DIR, cfg.EMBEDDINGS_FILE, cfg.METADATA_FILE
    return directory, directory / "fotos", directory / "embeddings.npz", directory / "cadastro.json"


def profile_exists(profile_id: str | None = None) -> bool:
    """Indica se o perfil selecionado possui metadados e embeddings armazenados."""
    if profile_id is None:
        profile_id = get_active_profile_id()
        if profile_id is None and cfg.PROFILE_DIR.exists():
            profile_id = LEGACY_PROFILE_ID
    if profile_id is None:
        return False
    directory, _, embeddings_file, metadata_file = _profile_files(profile_id)
    if directory.exists():
        if profile_id == LEGACY_PROFILE_ID:
            _secure_directory(directory.parent)
        else:
            _secure_directory(directory.parent.parent)
            _secure_directory(directory.parent)
        _secure_directory(directory)
    return metadata_file.exists() and embeddings_file.exists()


def list_profiles() -> list[dict]:
    """Lista perfis completos, incluindo cadastros legados compatíveis."""
    profiles = []
    if cfg.PROFILES_DIR.exists():
        _secure_directory(cfg.PROFILES_DIR.parent)
        _secure_directory(cfg.PROFILES_DIR)
        for directory in sorted(cfg.PROFILES_DIR.iterdir(), key=lambda item: item.name.casefold()):
            if not directory.is_dir():
                continue
            _secure_directory(directory)
            metadata_file = directory / "cadastro.json"
            embeddings_file = directory / "embeddings.npz"
            if not metadata_file.exists() or not embeddings_file.exists():
                continue
            try:
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(metadata, dict):
                continue
            profiles.append({
                "id": directory.name,
                "folder": directory.name,
                "nome": metadata.get("nome", directory.name),
                "total_fotografias": metadata.get("total_fotografias", 0),
            })

    if cfg.PROFILE_DIR.exists() and (cfg.PROFILE_DIR / "cadastro.json").exists() and (cfg.PROFILE_DIR / "embeddings.npz").exists():
        _secure_directory(cfg.PROFILE_DIR.parent)
        _secure_directory(cfg.PROFILE_DIR)
        try:
            metadata = json.loads((cfg.PROFILE_DIR / "cadastro.json").read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                return profiles
            profiles.append({
                "id": LEGACY_PROFILE_ID,
                "folder": cfg.PROFILE_DIR.name,
                "nome": metadata.get("nome", cfg.PROFILE_DIR.name),
                "total_fotografias": metadata.get("total_fotografias", 0),
            })
        except (OSError, json.JSONDecodeError):
            pass
    return profiles


def get_active_profile_id() -> str | None:
    """Lê o identificador ativo e retorna None se o arquivo ou perfil for inválido."""
    if not cfg.ACTIVE_PROFILE_FILE.exists():
        return None
    _secure_directory(cfg.ACTIVE_PROFILE_FILE.parent)
    _secure_file(cfg.ACTIVE_PROFILE_FILE)
    try:
        data = json.loads(cfg.ACTIVE_PROFILE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        profile_id = data.get("perfil_ativo")
    except (OSError, json.JSONDecodeError):
        return None
    return profile_id if isinstance(profile_id, str) and profile_exists(profile_id) else None


def set_active_profile(profile_id: str | None) -> None:
    """Seleciona um perfil de forma atômica ou remove a seleção quando recebe None."""
    if profile_id is not None and not profile_exists(profile_id):
        raise FileNotFoundError("O perfil selecionado não existe ou está incompleto.")
    _secure_directory(cfg.ACTIVE_PROFILE_FILE.parent)
    if profile_id is None:
        cfg.ACTIVE_PROFILE_FILE.unlink(missing_ok=True)
        return
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{cfg.ACTIVE_PROFILE_FILE.name}-", dir=cfg.ACTIVE_PROFILE_FILE.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
            json.dump({"perfil_ativo": profile_id}, destination, indent=2)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, cfg.ACTIVE_PROFILE_FILE)
    finally:
        temporary.unlink(missing_ok=True)
    _secure_file(cfg.ACTIVE_PROFILE_FILE)


def load_profile(profile_id: str | None = None):
    """Carrega metadados e embeddings do perfil indicado ou do perfil ativo."""
    if profile_id is None:
        profile_id = get_active_profile_id()
        if profile_id is None and profile_exists(LEGACY_PROFILE_ID):
            profile_id = LEGACY_PROFILE_ID
    if profile_id is None or not profile_exists(profile_id):
        return None, None
    _, _, embeddings_file, metadata_file = _profile_files(profile_id)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    with np.load(embeddings_file) as data:
        embeddings = data["embeddings"].astype(np.float32)
    return metadata, embeddings


def save_profile(name: str, photos_by_pose: dict, embeddings_by_pose: dict, profile_id: str | None = None):
    """Valida e grava fotos, embeddings e metadados preservando o cadastro anterior em falhas."""
    all_embeddings = []
    counts = {}
    for pose, photos in photos_by_pose.items():
        pose_embeddings = embeddings_by_pose.get(pose, [])
        if len(photos) != len(pose_embeddings):
            raise ValueError(f"Quantidade inconsistente de fotos e embeddings para a pose {pose}.")
        counts[pose] = len(photos)
        all_embeddings.extend(pose_embeddings)
    if not all_embeddings:
        raise ValueError("O cadastro não contém embeddings.")
    embedding_array = np.asarray(all_embeddings, dtype=np.float32)
    if embedding_array.ndim != 2 or not np.isfinite(embedding_array).all():
        raise ValueError("Os embeddings do cadastro são inválidos.")
    if np.any(np.linalg.norm(embedding_array, axis=1) == 0):
        raise ValueError("O cadastro contém um embedding vazio.")

    metadata = {
        "nome": name.strip() or "Pessoa cadastrada",
        "criado_em": datetime.now(timezone.utc).isoformat(),
        "modelo_reconhecimento": "ArcFace",
        "detector": "YuNet",
        "capturas_por_posicao": counts,
        "total_fotografias": sum(counts.values()),
    }

    if profile_id is None:
        profile_dir, photos_dir, embeddings_file, metadata_file = _profile_files(LEGACY_PROFILE_ID)
    else:
        profile_dir, photos_dir, embeddings_file, metadata_file = _profile_files(profile_id)
    metadata["profile_id"] = profile_id
    parent = profile_dir.parent
    if profile_id is None:
        _secure_directory(parent)
    else:
        _secure_directory(parent.parent)
        _secure_directory(parent)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{profile_dir.name}-tmp-", dir=parent))
    backup_dir = None
    try:
        photos_relative = photos_dir.relative_to(profile_dir)
        embeddings_relative = embeddings_file.relative_to(profile_dir)
        metadata_relative = metadata_file.relative_to(profile_dir)
        for pose, photos in photos_by_pose.items():
            folder = staging_dir / photos_relative / pose
            _secure_directory(folder)
            for index, image in enumerate(photos, start=1):
                import cv2
                path = folder / f"{index:03d}.jpg"
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Não foi possível salvar {path}")
                _secure_file(path)
        np.savez_compressed(staging_dir / embeddings_relative, embeddings=embedding_array)
        _secure_file(staging_dir / embeddings_relative)
        (staging_dir / metadata_relative).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _secure_file(staging_dir / metadata_relative)

        if profile_dir.exists():
            backup_dir = Path(tempfile.mkdtemp(prefix=f".{profile_dir.name}-backup-", dir=parent))
            backup_dir.rmdir()
            os.replace(profile_dir, backup_dir)
        try:
            os.replace(staging_dir, profile_dir)
        except Exception:
            if backup_dir is not None and backup_dir.exists():
                os.replace(backup_dir, profile_dir)
                backup_dir = None
            raise
        if backup_dir is not None:
            shutil.rmtree(backup_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
    return metadata


def delete_profile(profile_id: str | None = None):
    """Remove um perfil e limpa a seleção ativa quando ela aponta para esse perfil."""
    if profile_id is None:
        profile_id = get_active_profile_id() or (LEGACY_PROFILE_ID if cfg.PROFILE_DIR.exists() else None)
    if profile_id is None:
        return
    was_active = get_active_profile_id() == profile_id
    directory = _profile_directory(profile_id)
    if directory.exists():
        shutil.rmtree(directory)
    if was_active:
        set_active_profile(None)
