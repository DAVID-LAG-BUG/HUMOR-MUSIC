import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reconhecimento_facial import configuracoes as cfg
from reconhecimento_facial.armazenamento import (
    delete_profile,
    get_active_profile_id,
    list_profiles,
    load_profile,
    profile_id_for_name,
    save_profile,
    set_active_profile,
)


class SaveProfileTests(unittest.TestCase):
    """Verifica persistência, seleção, substituição e remoção de perfis."""

    def test_named_profiles_are_independent_selectable_and_removable(self):
        """Confirma que perfis nomeados são independentes, selecionáveis e removíveis."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            with patch.multiple(
                cfg,
                DATA_DIR=data_dir,
                PROFILES_DIR=data_dir / "perfis",
                ACTIVE_PROFILE_FILE=data_dir / "perfil_ativo.json",
                PROFILE_DIR=data_dir / "pessoa_cadastrada",
                PHOTOS_DIR=data_dir / "pessoa_cadastrada" / "fotos",
                EMBEDDINGS_FILE=data_dir / "pessoa_cadastrada" / "embeddings.npz",
                METADATA_FILE=data_dir / "pessoa_cadastrada" / "cadastro.json",
            ):
                ana_id = profile_id_for_name("Ana Silva")
                joao_id = profile_id_for_name("João Silva")
                self.assertEqual(ana_id, "Ana_Silva")
                self.assertEqual(joao_id, "João_Silva")
                for name, profile_id, value in (
                    ("Ana Silva", ana_id, 1.0),
                    ("João Silva", joao_id, 2.0),
                ):
                    save_profile(
                        name,
                        {"frontal": [np.zeros((4, 4, 3), dtype=np.uint8)]},
                        {"frontal": [np.full(3, value, dtype=np.float32)]},
                        profile_id=profile_id,
                    )

                set_active_profile(joao_id)
                metadata, embeddings = load_profile()
                self.assertEqual(metadata["nome"], "João Silva")
                np.testing.assert_array_equal(embeddings, [[2.0, 2.0, 2.0]])
                self.assertEqual({profile["id"] for profile in list_profiles()}, {ana_id, joao_id})

                delete_profile(ana_id)
                self.assertEqual([profile["id"] for profile in list_profiles()], [joao_id])
                self.assertEqual(get_active_profile_id(), joao_id)
                self.assertTrue((data_dir / "perfis" / joao_id / "cadastro.json").exists())

                delete_profile(joao_id)
                self.assertIsNone(get_active_profile_id())
                self.assertEqual(list_profiles(), [])

    def test_successful_replacement_uses_new_profile(self):
        """Confirma que um cadastro substituído passa a conter fotos e dados novos."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            profile_dir = Path(temporary_directory) / "pessoa_cadastrada"
            photos_dir = profile_dir / "fotos"
            embeddings_file = profile_dir / "embeddings.npz"
            metadata_file = profile_dir / "cadastro.json"
            with patch.multiple(
                cfg,
                PROFILE_DIR=profile_dir,
                PHOTOS_DIR=photos_dir,
                EMBEDDINGS_FILE=embeddings_file,
                METADATA_FILE=metadata_file,
            ):
                save_profile(
                    "Perfil anterior",
                    {"frontal": [np.zeros((4, 4, 3), dtype=np.uint8)]},
                    {"frontal": [np.ones(3, dtype=np.float32)]},
                )
                save_profile(
                    "Perfil novo",
                    {"frontal": [np.full((4, 4, 3), 255, dtype=np.uint8)]},
                    {"frontal": [np.full(3, 2, dtype=np.float32)]},
                )

                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                with np.load(embeddings_file) as data:
                    embeddings = data["embeddings"]
                self.assertEqual(metadata["nome"], "Perfil novo")
                np.testing.assert_array_equal(embeddings, [[2.0, 2.0, 2.0]])
                self.assertTrue((photos_dir / "frontal" / "001.jpg").exists())

    def test_failed_replacement_preserves_existing_profile(self):
        """Confirma que dados incompletos não substituem um perfil válido existente."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            profile_dir = Path(temporary_directory) / "pessoa_cadastrada"
            photos_dir = profile_dir / "fotos"
            embeddings_file = profile_dir / "embeddings.npz"
            metadata_file = profile_dir / "cadastro.json"
            with patch.multiple(
                cfg,
                PROFILE_DIR=profile_dir,
                PHOTOS_DIR=photos_dir,
                EMBEDDINGS_FILE=embeddings_file,
                METADATA_FILE=metadata_file,
            ):
                save_profile(
                    "Perfil anterior",
                    {"frontal": [np.zeros((4, 4, 3), dtype=np.uint8)]},
                    {"frontal": [np.ones(3, dtype=np.float32)]},
                )

                with self.assertRaises(ValueError):
                    save_profile("Perfil incompleto", {}, {})

                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                self.assertEqual(metadata["nome"], "Perfil anterior")
                self.assertTrue(embeddings_file.exists())

    def test_write_failure_preserves_existing_profile(self):
        """Confirma que uma falha ao gravar fotos preserva o perfil anterior."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            profile_dir = Path(temporary_directory) / "pessoa_cadastrada"
            photos_dir = profile_dir / "fotos"
            embeddings_file = profile_dir / "embeddings.npz"
            metadata_file = profile_dir / "cadastro.json"
            with patch.multiple(
                cfg,
                PROFILE_DIR=profile_dir,
                PHOTOS_DIR=photos_dir,
                EMBEDDINGS_FILE=embeddings_file,
                METADATA_FILE=metadata_file,
            ):
                save_profile(
                    "Perfil anterior",
                    {"frontal": [np.zeros((4, 4, 3), dtype=np.uint8)]},
                    {"frontal": [np.ones(3, dtype=np.float32)]},
                )

                with patch("cv2.imwrite", return_value=False):
                    with self.assertRaises(OSError):
                        save_profile(
                            "Perfil novo",
                            {"frontal": [np.zeros((4, 4, 3), dtype=np.uint8)]},
                            {"frontal": [np.ones(3, dtype=np.float32)]},
                        )

                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                self.assertEqual(metadata["nome"], "Perfil anterior")
                self.assertTrue((photos_dir / "frontal" / "001.jpg").exists())


if __name__ == "__main__":
    unittest.main()