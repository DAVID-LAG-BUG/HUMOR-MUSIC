from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QSpinBox, QInputDialog,
    QScrollArea, QTabWidget, QVBoxLayout, QWidget, QProgressBar,
)

from reconhecimento_facial import configuracoes as cfg
from reconhecimento_facial.face_engine import FaceEngine
from reconhecimento_facial.cadastro import POSE_INSTRUCTIONS, pose_matches, image_quality_ok
from reconhecimento_facial.armazenamento import (
    LEGACY_PROFILE_ID,
    delete_profile,
    get_active_profile_id,
    list_profiles,
    load_profile,
    profile_id_for_name,
    save_profile,
    set_active_profile,
)
from reconhecimento_facial.musica import MusicController, ROTULOS


class MainWindow(QMainWindow):
    """Janela principal para cadastro facial, reconhecimento e reprodução musical."""

    def __init__(self):
        """Inicializa o estado da aplicação, carrega o perfil ativo e abre a câmera."""
        super().__init__()
        self.setWindowTitle("Humor-Musica | Reconhecimento individual")
        self.resize(1180, 780)
        self.engine = None
        self.cap = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.future_kind = None
        self.last_identity_check = 0.0
        self.last_emotion_check = 0.0
        self.last_emotion = "Aguardando"
        self.last_confidence = 0.0
        self.last_box = None
        self.target_crop = None
        self.target_present = False
        self.music_was_playing = False
        self.music = MusicController()
        profiles = list_profiles()
        self.active_profile_id = get_active_profile_id()
        if self.active_profile_id is None and len(profiles) == 1:
            self.active_profile_id = profiles[0]["id"]
            set_active_profile(self.active_profile_id)
        if self.active_profile_id is None:
            self.metadata, self.embeddings = None, None
        else:
            self.metadata, self.embeddings = load_profile(self.active_profile_id)
        self.pending_profile_id = None
        self.enrolling = False
        self.enrollment_generation = 0
        self.enrollment_future_generation = None
        self.recognition_before_enrollment = False
        self.enroll_pose_index = 0
        self.frames_per_pose = cfg.DEFAULT_FRAMES_PER_POSE
        self.photos_by_pose = {}
        self.embeddings_by_pose = {}
        self.last_capture = 0.0
        self.capture_gap = 0.45
        self.identity_overlay = None
        self.pending_identity_scan = None
        self.pending_track_emotion = None
        self.track_end_time = None
        self.track_end_pending = False
        self.recognition_enabled = self.embeddings is not None
        self.build_ui()
        if self.recognition_enabled:
            self.start_button.setText("Pausar reconhecimento")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        self.open_camera()

    def build_ui(self):
        """Cria as abas de câmera, configurações e cadastro facial."""
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #202329; color: #eceff4; font-size: 14px; }
            QTabWidget::pane { border: 1px solid #454b55; }
            QPushButton { background: #3b4252; border: 1px solid #596273; padding: 9px 14px; border-radius: 6px; }
            QPushButton:hover { background: #4c566a; }
            QPushButton:disabled { color: #777; background: #292d34; }
            QLineEdit, QSpinBox, QDoubleSpinBox { background: #2e3440; border: 1px solid #596273; padding: 6px; }
            QProgressBar { border: 1px solid #596273; border-radius: 4px; text-align: center; }
            QProgressBar::chunk { background: #88c0d0; }
        """)
        root = QWidget(); self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.tabs = QTabWidget(); layout.addWidget(self.tabs)

        camera_tab = QWidget(); camera_layout = QVBoxLayout(camera_tab)
        self.video = QLabel("Inicializando câmera...")
        self.video.setAlignment(Qt.AlignCenter); self.video.setMinimumSize(800, 480)
        self.video.setStyleSheet("background:#111; border:1px solid #596273;")
        camera_layout.addWidget(self.video, 1)
        self.status = QLabel("Carregando...")
        camera_layout.addWidget(self.status)
        row = QHBoxLayout()
        self.start_button = QPushButton("Iniciar reconhecimento")
        self.start_button.clicked.connect(self.toggle_recognition)
        self.enroll_button = QPushButton("Cadastrar / substituir pessoa")
        self.enroll_button.clicked.connect(self.start_enrollment)
        self.stop_button = QPushButton("Parar música")
        self.stop_button.clicked.connect(self.stop_music)
        row.addWidget(self.start_button); row.addWidget(self.enroll_button); row.addWidget(self.stop_button)
        camera_layout.addLayout(row)
        self.tabs.addTab(camera_tab, "Câmera e monitoramento")

        settings_tab = QWidget(); form = QFormLayout(settings_tab)
        self.name_input = QLineEdit(self.metadata.get("nome", "") if self.metadata else "")
        self.frames_spin = QSpinBox(); self.frames_spin.setRange(5, 50); self.frames_spin.setValue(cfg.DEFAULT_FRAMES_PER_POSE)
        self.threshold_spin = QDoubleSpinBox(); self.threshold_spin.setRange(0.30, 0.68); self.threshold_spin.setSingleStep(0.01); self.threshold_spin.setValue(cfg.DEFAULT_MATCH_THRESHOLD)
        self.identity_interval = QDoubleSpinBox(); self.identity_interval.setRange(1.0, 1.0); self.identity_interval.setValue(1.0)
        self.auto_recognition = QCheckBox("Reconhecer automaticamente ao iniciar"); self.auto_recognition.setChecked(self.recognition_enabled)
        form.addRow("Nome/identificador local:", self.name_input)
        form.addRow("Fotografias por ângulo:", self.frames_spin)
        form.addRow("Distância máxima (cosseno):", self.threshold_spin)
        form.addRow("Verificação de identidade e emoção (s):", self.identity_interval)
        form.addRow(self.auto_recognition)
        self.profile_label = QLabel(self.profile_description())
        form.addRow("Cadastro atual:", self.profile_label)
        self.manage_profiles_button = QPushButton("Gerenciar perfis")
        self.manage_profiles_button.clicked.connect(self.manage_profiles)
        form.addRow(self.manage_profiles_button)
        self.tabs.addTab(settings_tab, "Configurações")

        self.enroll_tab = QWidget(); enroll_layout = QVBoxLayout(self.enroll_tab)
        self.enroll_instruction = QLabel("O cadastro ainda não foi iniciado.")
        self.enroll_instruction.setWordWrap(True)
        self.progress = QProgressBar(); self.progress.setRange(0, 75); self.progress.setValue(0)
        self.enroll_cancel = QPushButton("Cancelar cadastro"); self.enroll_cancel.clicked.connect(self.cancel_enrollment)
        enroll_layout.addWidget(self.enroll_instruction); enroll_layout.addWidget(self.progress); enroll_layout.addWidget(self.enroll_cancel); enroll_layout.addStretch()
        self.tabs.addTab(self.enroll_tab, "Cadastro facial")

    def profile_description(self):
        """Retorna um resumo legível do perfil atualmente carregado."""
        if not self.metadata:
            return "Nenhuma pessoa cadastrada."
        folder = "pessoa_cadastrada" if self.active_profile_id == LEGACY_PROFILE_ID else self.active_profile_id
        return f"{self.metadata.get('nome')} | Pasta: {folder} | {self.metadata.get('total_fotografias', 0)} fotografias."

    def open_camera(self):
        """Abre a câmera configurada e informa na interface se ela estiver indisponível."""
        self.cap = cv2.VideoCapture(cfg.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMERA_HEIGHT)
        if not self.cap.isOpened():
            self.status.setText("Não foi possível abrir a câmera. Verifique CAMERA_INDEX e permissões.")

    def ensure_engine(self):
        """Cria o mecanismo facial sob demanda e atualiza o status durante o carregamento."""
        if self.engine is None:
            self.status.setText("Carregando detector facial e modelo ArcFace; a primeira execução pode baixar arquivos...")
            QApplication.processEvents()
            self.engine = FaceEngine()

    def toggle_recognition(self):
        """Alterna o reconhecimento, exigindo um perfil cadastrado para ativá-lo."""
        if self.embeddings is None:
            QMessageBox.warning(self, "Cadastro necessário", "Cadastre uma pessoa antes de iniciar o reconhecimento.")
            return
        self.recognition_enabled = not self.recognition_enabled
        self.start_button.setText("Pausar reconhecimento" if self.recognition_enabled else "Iniciar reconhecimento")
        if not self.recognition_enabled:
            self.target_present = False; self.last_box = None

    def start_enrollment(self):
        """Valida consentimento e câmera, prepara as capturas e inicia um cadastro."""
        if self.cap is None or not self.cap.isOpened():
            QMessageBox.warning(self, "Câmera indisponível", "Não foi possível acessar a câmera."); return
        name, accepted = QInputDialog.getText(
            self,
            "Nome do perfil",
            "Digite o nome da pessoa para identificar a pasta do perfil:",
            QLineEdit.Normal,
            self.name_input.text().strip(),
        )
        if not accepted:
            return
        name = name.strip()
        self.name_input.setText(name)
        try:
            profile_id = profile_id_for_name(name)
        except ValueError as exc:
            QMessageBox.warning(self, "Nome necessário", str(exc)); return
        existing = next((profile for profile in list_profiles() if profile["id"] == profile_id), None)
        if existing and QMessageBox.question(
            self,
            "Substituir perfil",
            f"Já existe o perfil '{existing['folder']}'. Deseja substituir as fotografias e os dados faciais deste perfil?",
            QMessageBox.Yes | QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        answer = QMessageBox.question(self, "Cadastro biométrico", "O cadastro armazenará fotografias e representações biométricas localmente. Confirme que a pessoa autorizou o cadastro. Deseja continuar?", QMessageBox.Yes | QMessageBox.No)
        if answer != QMessageBox.Yes: return
        try:
            self.ensure_engine()
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao carregar modelos", str(exc)); return
        self.recognition_before_enrollment = self.recognition_enabled
        self.pending_profile_id = profile_id
        self.enrollment_generation += 1
        self.enrolling = True
        self.recognition_enabled = False
        self.enroll_pose_index = 0
        self.frames_per_pose = self.frames_spin.value()
        self.photos_by_pose = {pose: [] for pose in cfg.POSES}
        self.embeddings_by_pose = {pose: [] for pose in cfg.POSES}
        self.progress.setRange(0, self.frames_per_pose * len(cfg.POSES)); self.progress.setValue(0)
        self.tabs.setCurrentWidget(self.enroll_tab)
        self.update_enroll_instruction()

    def update_enroll_instruction(self):
        """Atualiza a instrução de pose e a contagem de capturas da etapa atual."""
        if not self.enrolling: return
        pose = cfg.POSES[self.enroll_pose_index]
        count = len(self.photos_by_pose[pose])
        self.enroll_instruction.setText(
            f"Cadastro de uma única pessoa. Etapa {self.enroll_pose_index+1}/4: {POSE_INSTRUCTIONS[pose]}. "
            f"Capturas aprovadas: {count}/{self.frames_per_pose}. Mantenha boa iluminação e evite movimentos bruscos."
        )

    def cancel_enrollment(self):
        """Cancela o cadastro em andamento sem gravar o perfil parcial."""
        self.abort_enrollment("Cadastro cancelado. Nenhum perfil novo foi salvo.")

    def abort_enrollment(self, message):
        """Interrompe o cadastro, invalida tarefas pendentes e restaura o estado anterior."""
        self.enrolling = False
        self.pending_profile_id = None
        self.enrollment_generation += 1
        self.recognition_enabled = self.embeddings is not None and self.recognition_before_enrollment
        self.start_button.setText("Pausar reconhecimento" if self.recognition_enabled else "Iniciar reconhecimento")
        self.enroll_instruction.setText(message)

    def complete_enrollment(self):
        """Persiste fotos e embeddings, seleciona o novo perfil e habilita o reconhecimento."""
        try:
            metadata = save_profile(
                self.name_input.text(),
                self.photos_by_pose,
                self.embeddings_by_pose,
                profile_id=self.pending_profile_id,
            )
            set_active_profile(self.pending_profile_id)
            self.active_profile_id = self.pending_profile_id
            self.metadata, self.embeddings = load_profile(self.active_profile_id)
            self.target_present = False
            self.last_box = None
            self.target_crop = None
            self.identity_overlay = None
            self.pending_identity_scan = None
            self.last_identity_check = 0.0
            self.profile_label.setText(self.profile_description())
            self.recognition_enabled = True
            self.auto_recognition.setChecked(True)
            self.start_button.setText("Pausar reconhecimento")
            self.enroll_instruction.setText(f"Cadastro concluído: {metadata['total_fotografias']} fotografias armazenadas.")
            QMessageBox.information(self, "Cadastro concluído", "A pessoa foi cadastrada. O reconhecimento individual está habilitado.")
        except Exception as exc:
            QMessageBox.critical(self, "Falha ao salvar cadastro", str(exc))
            self.abort_enrollment(
                f"Falha ao salvar cadastro: {exc}. O perfil anterior foi preservado."
            )
            return
        self.enrolling = False
        self.pending_profile_id = None

    def apply_active_profile(self, profile_id):
        """Carrega o perfil escolhido e limpa o estado associado à identidade anterior."""
        metadata, embeddings = load_profile(profile_id) if profile_id is not None else (None, None)
        set_active_profile(profile_id)
        self.active_profile_id = profile_id
        self.metadata, self.embeddings = metadata, embeddings
        self.recognition_enabled = embeddings is not None
        self.auto_recognition.setChecked(self.recognition_enabled)
        self.start_button.setText("Pausar reconhecimento" if self.recognition_enabled else "Iniciar reconhecimento")
        self.name_input.setText(metadata.get("nome", "") if metadata else "")
        self.profile_label.setText(self.profile_description())
        self.target_present = False
        self.last_box = None
        self.target_crop = None
        self.identity_overlay = None
        self.pending_identity_scan = None
        self.pending_track_emotion = None
        self.last_identity_check = 0.0
        self.last_emotion = "Aguardando"
        self.last_confidence = 0.0
        self.music.stop()
        self.music.samples.clear()

    def manage_profiles(self):
        """Abre a janela para ativar ou remover perfis faciais salvos."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Gerenciar perfis de rosto")
        dialog.resize(700, 420)
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        rows_container = QWidget(scroll)
        rows_layout = QVBoxLayout(rows_container)
        scroll.setWidget(rows_container)
        layout.addWidget(scroll)
        close_button = QPushButton("Fechar")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button, alignment=Qt.AlignRight)

        def refresh_rows():
            """Reconstrói a lista de perfis e seus comandos de gerenciamento."""
            while rows_layout.count():
                item = rows_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            profiles = list_profiles()
            if not profiles:
                rows_layout.addWidget(QLabel("Nenhum perfil cadastrado."))
                return
            for profile in profiles:
                row = QWidget(dialog)
                row_layout = QHBoxLayout(row)
                location = (
                    f"dados_faciais/{profile['folder']}"
                    if profile["id"] == LEGACY_PROFILE_ID
                    else f"dados_faciais/perfis/{profile['folder']}"
                )
                label = QLabel(
                    f"{profile['folder']}  |  {profile['nome']}  |  "
                    f"{profile['total_fotografias']} fotos\n{location}"
                )
                label.setWordWrap(True)
                row_layout.addWidget(label, 1)
                use_button = QPushButton("Em uso" if profile["id"] == self.active_profile_id else "Usar")
                use_button.setEnabled(profile["id"] != self.active_profile_id)
                use_button.clicked.connect(
                    lambda checked=False, selected_id=profile["id"]: activate(selected_id)
                )
                row_layout.addWidget(use_button)
                remove_button = QPushButton("Remover")
                remove_button.clicked.connect(
                    lambda checked=False, selected=profile: remove(selected)
                )
                row_layout.addWidget(remove_button)
                rows_layout.addWidget(row)

        def activate(profile_id):
            """Ativa um perfil selecionado e atualiza as linhas da janela."""
            try:
                self.apply_active_profile(profile_id)
            except Exception as exc:
                QMessageBox.critical(dialog, "Não foi possível usar o perfil", str(exc))
                return
            refresh_rows()

        def remove(profile):
            """Solicita confirmação, remove um perfil e seleciona outro se necessário."""
            if QMessageBox.question(
                dialog,
                "Remover perfil",
                f"Remover o perfil '{profile['folder']}' e todas as fotografias e dados faciais associados?",
                QMessageBox.Yes | QMessageBox.No,
            ) != QMessageBox.Yes:
                return
            was_active = profile["id"] == self.active_profile_id
            try:
                delete_profile(profile["id"])
                if was_active:
                    remaining = list_profiles()
                    next_profile = remaining[0]["id"] if remaining else None
                    self.apply_active_profile(next_profile)
            except Exception as exc:
                QMessageBox.critical(dialog, "Não foi possível remover o perfil", str(exc))
                return
            refresh_rows()

        refresh_rows()
        dialog.exec()

    def stop_music(self):
        """Interrompe a faixa atual, descarta amostras e atualiza o status."""
        self.music.stop(); self.music.samples.clear()
        self.status.setText("Reprodução interrompida pelo usuário.")

    def process_future(self):
        """Consome o resultado de uma tarefa assíncrona de cadastro ou identificação."""
        if self.future is None or not self.future.done(): return
        kind = self.future_kind
        current_enrollment = (
            kind == "enroll"
            and self.enrolling
            and self.enrollment_future_generation == self.enrollment_generation
        )
        try:
            result = self.future.result()
            if kind == "enroll":
                if not current_enrollment:
                    return
                pose, crop, vector = result
                self.photos_by_pose[pose].append(crop)
                self.embeddings_by_pose[pose].append(vector)
                self.progress.setValue(self.progress.value() + 1)
                if len(self.photos_by_pose[pose]) >= self.frames_per_pose:
                    self.enroll_pose_index += 1
                    if self.enroll_pose_index >= len(cfg.POSES): self.complete_enrollment()
                self.update_enroll_instruction()
            elif kind == "identity":
                if self.enrolling or result[5] != self.active_profile_id:
                    return
                scan_time = result[4]
                track_was_playing = result[6]
                if track_was_playing and result[2]:
                    self.music.samples.append(result[2])
                if self.pending_track_emotion is not None and scan_time < self.track_end_time:
                    self.target_present = False
                    self.last_box = None
                    self.target_crop = None
                    self.last_identity_check = self.track_end_time - self.identity_interval.value()
                elif result[0] is None:
                    self.target_present = False
                    self.last_box = None
                    self.target_crop = None
                    if self.pending_track_emotion is not None:
                        self.pending_track_emotion = None
                        self.status.setText("Pessoa cadastrada ausente; nenhuma próxima música será tocada.")
                else:
                    box, matched_crop, emotions, scanned_frame = result[:4]
                    self.target_present = True
                    self.last_box = box
                    self.target_crop = matched_crop
                    if self.pending_track_emotion is not None:
                        next_emotion = self.pending_track_emotion
                        self.pending_track_emotion = None
                        try:
                            track = self.music.play_for_emotion(next_emotion)
                            if track:
                                self.status.setText(f"Pessoa cadastrada confirmada | Próxima: {track.name}")
                        except RuntimeError as exc:
                            self.status.setText(str(exc))
                    elif emotions:
                        if not track_was_playing and not self.track_end_pending and not self.music_was_playing:
                            key = max(emotions, key=emotions.get)
                            self.last_emotion = ROTULOS.get(key, key)
                            self.last_confidence = float(emotions[key])
                            track = self.music.play_for_emotion(key)
                            if track:
                                self.status.setText(f"Emoção inicial: {self.last_emotion} | Tocando: {track.name}")
                    self.identity_overlay = (scanned_frame, box)
                    if emotions:
                        key = max(emotions, key=emotions.get)
                        self.last_emotion = ROTULOS.get(key, key)
                        self.last_confidence = float(emotions[key])
                if not self.target_present:
                    self.last_emotion = "Pessoa cadastrada não encontrada"
                    self.last_confidence = 0
        except Exception as exc:
            if kind == "enroll" and current_enrollment:
                self.abort_enrollment(
                    f"Falha ao gerar amostra facial: {exc}. "
                    "Cadastro interrompido; o perfil anterior foi preservado."
                )
            else:
                self.status.setText(f"Falha no processamento: {exc}")
        finally:
            self.future = None; self.future_kind = None; self.enrollment_future_generation = None

    def update_frame(self):
        """Lê e renderiza um quadro, conduzindo cadastro, identificação e ciclo musical."""
        if self.cap is None or not self.cap.isOpened(): return
        ok, frame = self.cap.read()
        if not ok: return
        frame = cv2.flip(frame, 1)
        now = time.monotonic()
        self.process_future()
        detections = None
        try:
            if self.enrolling:
                self.ensure_engine()
                detections = self.engine.detect(frame)
                if len(detections) == 1:
                    detection = detections[0]
                    yaw, pitch, _ = self.engine.estimate_pose(detection, frame.shape)
                    pose = cfg.POSES[self.enroll_pose_index]
                    crop = detection["crop"]
                    if pose_matches(pose, yaw, pitch) and image_quality_ok(crop) and now - self.last_capture >= self.capture_gap and self.future is None:
                        self.last_capture = now
                        self.future = self.executor.submit(self.make_enrollment_sample, pose, crop.copy())
                        self.future_kind = "enroll"
                        self.enrollment_future_generation = self.enrollment_generation
                    x, y, w, h = detection["box"]
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (0,200,255), 2)
                    cv2.putText(frame, f"yaw {yaw:.0f} pitch {pitch:.0f}", (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,200,255), 2)
                else:
                    self.enroll_instruction.setText("Para cadastrar, mantenha somente uma pessoa visível na câmera.")
            elif self.recognition_enabled and self.embeddings is not None:
                self.ensure_engine()
                detections = self.engine.detect(frame)
                if self.track_end_pending and self.future is None:
                    self.finalize_track(now, detections, frame.copy())
                elif self.future is None and now - self.last_identity_check >= self.identity_interval.value():
                    self.last_identity_check = now
                    if detections:
                        self.submit_identity_scan(
                            detections,
                            frame.copy(),
                            now,
                            self.threshold_spin.value(),
                            self.pending_track_emotion is None,
                        )
                    else:
                        self.target_present = False
                        self.last_box = None
                        self.target_crop = None
                        if self.pending_track_emotion is not None:
                            self.pending_track_emotion = None
                            self.status.setText("Pessoa cadastrada ausente; nenhuma próxima música será tocada.")
                if not self.target_present:
                    cv2.putText(frame, "Aguardando pessoa cadastrada", (20,50), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,180,255), 2)
            elif not self.enrolling:
                cv2.putText(frame, "Reconhecimento pausado", (20,50), cv2.FONT_HERSHEY_SIMPLEX, .8, (220,220,220), 2)
        except Exception as exc:
            self.status.setText(f"Erro: {exc}")
            if self.enrolling:
                self.abort_enrollment(
                    f"Falha durante a captura facial: {exc}. "
                    "Cadastro interrompido; o perfil anterior foi preservado."
                )
        # Ao terminar uma faixa, calcula a média das emoções observadas durante
        # a reprodução e escolhe a próxima faixa pela emoção predominante.
        playing_now = self.music.is_playing()
        if self.music_was_playing and not playing_now:
            self.track_end_pending = True
            self.track_end_time = now
            self.pending_track_emotion = None
            self.target_present = False
            self.last_box = None
            self.target_crop = None
            self.identity_overlay = None
        self.music_was_playing = self.music.is_playing()

        if self.identity_overlay is not None:
            frame, box = self.identity_overlay
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,200,0), 3)
            cv2.putText(frame, "PESSOA CADASTRADA", (x,y-12), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,200,0), 2)
            self.identity_overlay = None
        cv2.putText(frame, f"Emocao: {self.last_emotion} ({self.last_confidence:.0f}%)", (20, frame.shape[0]-25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if not self.enrolling and self.recognition_enabled:
            self.status.setText(f"Identidade: {'confirmada' if self.target_present else 'não localizada'} | Emoção: {self.last_emotion} | Música: {'tocando' if self.music.is_playing() else 'aguardando'}")

    def make_enrollment_sample(self, pose, crop):
        """Gera o embedding de uma captura facial e o associa à pose solicitada."""
        vector = self.engine.embedding(crop)
        return pose, crop, vector

    def submit_identity_scan(self, detections, frame, scanned_at, threshold, analyze_emotion):
        """Agenda a identificação dos rostos detectados fora da thread da interface."""
        crops = [item["crop"] for item in detections]
        boxes = [item["box"] for item in detections]
        profile_embeddings = self.embeddings.copy()
        profile_id = self.active_profile_id
        track_was_playing = self.music.is_playing()
        self.last_identity_check = scanned_at
        self.future = self.executor.submit(
            self.identify_any,
            crops,
            boxes,
            frame,
            scanned_at,
            threshold,
            analyze_emotion,
            profile_embeddings,
            profile_id,
            track_was_playing,
        )
        self.future_kind = "identity"

    def identify_any(self, crops, boxes, frame, scanned_at, threshold, analyze_emotion, embeddings, profile_id, track_was_playing):
        """Localiza o rosto cadastrado e analisa sua emoção somente após a correspondência."""
        best = None
        best_distance = float("inf")
        for crop, box in zip(crops, boxes):
            try:
                found, distance = self.engine.identify(crop, embeddings, threshold)
            except Exception:
                continue
            if found and distance < best_distance:
                best_distance = distance
                best = (box, crop, None, frame, scanned_at, profile_id, track_was_playing)
        if best is not None and analyze_emotion:
            try:
                emotions = self.engine.analyze_emotion(best[1].copy())
            except Exception:
                emotions = None
            best = (best[0], best[1], emotions, best[3], best[4], best[5], best[6])
        return best if best is not None else (None, None, None, frame, scanned_at, profile_id, track_was_playing)

    def finalize_track(self, now, detections, frame):
        """Calcula a emoção média da faixa e pede confirmação antes da próxima música."""
        averages = self.music.average(self.music.samples)
        self.music.samples.clear()
        self.track_end_pending = False
        self.pending_track_emotion = None
        self.last_identity_check = now
        if not averages or not self.recognition_enabled or self.embeddings is None:
            self.status.setText("Não houve amostras emocionais válidas; nenhuma próxima música será tocada.")
            return
        dominant = max(averages, key=averages.get)
        self.pending_track_emotion = dominant
        self.track_end_time = now
        self.last_emotion = ROTULOS.get(dominant, dominant)
        self.last_confidence = float(averages[dominant])
        if not detections:
            self.pending_track_emotion = None
            self.status.setText("Pessoa cadastrada ausente; nenhuma próxima música será tocada.")
            return
        self.submit_identity_scan(
            detections,
            frame,
            now,
            self.threshold_spin.value(),
            False,
        )

    @staticmethod
    def closest_detection(detections, previous_box):
        """Retorna a detecção espacialmente mais próxima da caixa facial anterior."""
        if not detections:
            return None
        px, py, pw, ph = previous_box
        pcx, pcy = px + pw / 2, py + ph / 2
        # Associação simples por proximidade do centro e tamanho; a identidade
        # completa continua sendo revalidada no intervalo configurado.
        def score(item):
            """Pontua a proximidade entre uma detecção e a caixa facial anterior."""
            x, y, w, h = item["box"]
            cx, cy = x + w / 2, y + h / 2
            center_distance = ((cx-pcx)**2 + (cy-pcy)**2) ** 0.5
            size_penalty = abs(w-pw) + abs(h-ph)
            return center_distance + 0.25 * size_penalty
        candidate = min(detections, key=score)
        x, y, w, h = candidate["box"]
        distance = (((x+w/2-pcx)**2 + (y+h/2-pcy)**2) ** 0.5)
        if distance > max(100, 1.5 * max(pw, ph)):
            return None
        return candidate

    def closeEvent(self, event):
        """Libera câmera, reprodução e executor ao fechar a janela."""
        self.timer.stop()
        if self.cap is not None: self.cap.release()
        self.music.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        event.accept()


def main():
    """Cria a aplicação Qt, exibe a janela principal e executa seu loop de eventos."""
    app = QApplication(sys.argv)
    window = MainWindow(); window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
