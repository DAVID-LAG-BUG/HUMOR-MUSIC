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
    QApplication, QCheckBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QSpinBox,
    QTabWidget, QVBoxLayout, QWidget, QProgressBar,
)

from reconhecimento_facial import configuracoes as cfg
from reconhecimento_facial.face_engine import FaceEngine
from reconhecimento_facial.cadastro import POSE_INSTRUCTIONS, pose_matches, image_quality_ok
from reconhecimento_facial.armazenamento import load_profile, save_profile, delete_profile
from reconhecimento_facial.musica import MusicController, ROTULOS


class MainWindow(QMainWindow):
    def __init__(self):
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
        self.metadata, self.embeddings = load_profile()
        self.enrolling = False
        self.enroll_pose_index = 0
        self.frames_per_pose = cfg.DEFAULT_FRAMES_PER_POSE
        self.photos_by_pose = {}
        self.embeddings_by_pose = {}
        self.last_capture = 0.0
        self.capture_gap = 0.45
        self.recognition_enabled = self.embeddings is not None
        self.build_ui()
        if self.recognition_enabled:
            self.start_button.setText("Pausar reconhecimento")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        self.open_camera()

    def build_ui(self):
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
        self.threshold_spin = QDoubleSpinBox(); self.threshold_spin.setRange(0.30, 0.95); self.threshold_spin.setSingleStep(0.01); self.threshold_spin.setValue(cfg.DEFAULT_MATCH_THRESHOLD)
        self.identity_interval = QDoubleSpinBox(); self.identity_interval.setRange(0.2, 5.0); self.identity_interval.setSingleStep(0.1); self.identity_interval.setValue(cfg.DEFAULT_RECOGNITION_INTERVAL)
        self.emotion_interval = QDoubleSpinBox(); self.emotion_interval.setRange(0.2, 5.0); self.emotion_interval.setSingleStep(0.1); self.emotion_interval.setValue(cfg.DEFAULT_EMOTION_INTERVAL_IDLE)
        self.emotion_fps = QDoubleSpinBox(); self.emotion_fps.setRange(1, 10); self.emotion_fps.setSingleStep(0.5); self.emotion_fps.setValue(cfg.DEFAULT_EMOTION_FPS_MUSIC)
        self.auto_recognition = QCheckBox("Reconhecer automaticamente ao iniciar"); self.auto_recognition.setChecked(self.recognition_enabled)
        form.addRow("Nome/identificador local:", self.name_input)
        form.addRow("Fotografias por ângulo:", self.frames_spin)
        form.addRow("Distância máxima (cosseno):", self.threshold_spin)
        form.addRow("Intervalo de reconhecimento (s):", self.identity_interval)
        form.addRow("Intervalo emocional sem música (s):", self.emotion_interval)
        form.addRow("Análises emocionais durante música (por segundo):", self.emotion_fps)
        form.addRow(self.auto_recognition)
        self.profile_label = QLabel(self.profile_description())
        form.addRow("Cadastro atual:", self.profile_label)
        self.delete_button = QPushButton("Apagar cadastro facial e fotografias")
        self.delete_button.clicked.connect(self.delete_enrollment)
        form.addRow(self.delete_button)
        self.tabs.addTab(settings_tab, "Configurações")

        self.enroll_tab = QWidget(); enroll_layout = QVBoxLayout(self.enroll_tab)
        self.enroll_instruction = QLabel("O cadastro ainda não foi iniciado.")
        self.enroll_instruction.setWordWrap(True)
        self.progress = QProgressBar(); self.progress.setRange(0, 75); self.progress.setValue(0)
        self.enroll_cancel = QPushButton("Cancelar cadastro"); self.enroll_cancel.clicked.connect(self.cancel_enrollment)
        enroll_layout.addWidget(self.enroll_instruction); enroll_layout.addWidget(self.progress); enroll_layout.addWidget(self.enroll_cancel); enroll_layout.addStretch()
        self.tabs.addTab(self.enroll_tab, "Cadastro facial")

    def profile_description(self):
        if not self.metadata:
            return "Nenhuma pessoa cadastrada."
        return f"{self.metadata.get('nome')} — {self.metadata.get('total_fotografias', 0)} fotografias."

    def open_camera(self):
        self.cap = cv2.VideoCapture(cfg.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMERA_HEIGHT)
        if not self.cap.isOpened():
            self.status.setText("Não foi possível abrir a câmera. Verifique CAMERA_INDEX e permissões.")

    def ensure_engine(self):
        if self.engine is None:
            self.status.setText("Carregando detector facial e modelo ArcFace; a primeira execução pode baixar arquivos...")
            QApplication.processEvents()
            self.engine = FaceEngine()

    def toggle_recognition(self):
        if self.embeddings is None:
            QMessageBox.warning(self, "Cadastro necessário", "Cadastre uma pessoa antes de iniciar o reconhecimento.")
            return
        self.recognition_enabled = not self.recognition_enabled
        self.start_button.setText("Pausar reconhecimento" if self.recognition_enabled else "Iniciar reconhecimento")
        if not self.recognition_enabled:
            self.target_present = False; self.last_box = None

    def start_enrollment(self):
        if self.cap is None or not self.cap.isOpened():
            QMessageBox.warning(self, "Câmera indisponível", "Não foi possível acessar a câmera."); return
        answer = QMessageBox.question(self, "Cadastro biométrico", "O cadastro armazenará fotografias e representações biométricas localmente. Confirme que a pessoa autorizou o cadastro. Deseja continuar?", QMessageBox.Yes | QMessageBox.No)
        if answer != QMessageBox.Yes: return
        try:
            self.ensure_engine()
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao carregar modelos", str(exc)); return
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
        if not self.enrolling: return
        pose = cfg.POSES[self.enroll_pose_index]
        count = len(self.photos_by_pose[pose])
        self.enroll_instruction.setText(
            f"Cadastro de uma única pessoa. Etapa {self.enroll_pose_index+1}/5: {POSE_INSTRUCTIONS[pose]}. "
            f"Capturas aprovadas: {count}/{self.frames_per_pose}. Mantenha boa iluminação e evite movimentos bruscos."
        )

    def cancel_enrollment(self):
        self.enrolling = False
        self.enroll_instruction.setText("Cadastro cancelado. Nenhum perfil novo foi salvo.")

    def complete_enrollment(self):
        try:
            metadata = save_profile(self.name_input.text(), self.photos_by_pose, self.embeddings_by_pose)
            self.metadata, self.embeddings = load_profile()
            self.profile_label.setText(self.profile_description())
            self.recognition_enabled = True
            self.auto_recognition.setChecked(True)
            self.start_button.setText("Pausar reconhecimento")
            self.enroll_instruction.setText(f"Cadastro concluído: {metadata['total_fotografias']} fotografias armazenadas.")
            QMessageBox.information(self, "Cadastro concluído", "A pessoa foi cadastrada. O reconhecimento individual está habilitado.")
        except Exception as exc:
            QMessageBox.critical(self, "Falha ao salvar cadastro", str(exc))
        self.enrolling = False

    def delete_enrollment(self):
        if QMessageBox.question(self, "Excluir cadastro", "Isso apagará as fotografias e embeddings faciais locais. Continuar?", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        delete_profile(); self.metadata = None; self.embeddings = None; self.recognition_enabled = False
        self.profile_label.setText(self.profile_description()); self.start_button.setText("Iniciar reconhecimento")
        self.last_box = None; self.target_present = False

    def stop_music(self):
        self.music.stop(); self.music.samples.clear()
        self.status.setText("Reprodução interrompida pelo usuário.")

    def process_future(self):
        if self.future is None or not self.future.done(): return
        kind = self.future_kind
        try:
            result = self.future.result()
            if kind == "enroll":
                pose, crop, vector = result
                self.photos_by_pose[pose].append(crop)
                self.embeddings_by_pose[pose].append(vector)
                self.progress.setValue(self.progress.value() + 1)
                if len(self.photos_by_pose[pose]) >= self.frames_per_pose:
                    self.enroll_pose_index += 1
                    if self.enroll_pose_index >= len(cfg.POSES): self.complete_enrollment()
                self.update_enroll_instruction()
            elif kind == "identity":
                found, distance, box, matched_crop = result
                self.target_present = found
                self.last_box = box if found else None
                self.target_crop = matched_crop if found else None
                if not found:
                    self.last_emotion = "Pessoa cadastrada não encontrada"
                    self.last_confidence = 0
                    # Não deixar emoções de terceiros entrarem na média.
            elif kind == "emotion":
                if result:
                    if self.music.is_playing():
                        self.music.samples.append(result)
                    key = max(result, key=result.get)
                    self.last_emotion = ROTULOS.get(key, key)
                    self.last_confidence = float(result[key])
                    if not self.music.is_playing():
                        track = self.music.play_for_emotion(key)
                        if track:
                            self.status.setText(f"Emoção inicial: {self.last_emotion} | Tocando: {track.name}")
        except Exception as exc:
            self.status.setText(f"Falha no processamento: {exc}")
        finally:
            self.future = None; self.future_kind = None

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened(): return
        ok, frame = self.cap.read()
        if not ok: return
        frame = cv2.flip(frame, 1)
        now = time.monotonic()
        self.process_future()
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
                    x, y, w, h = detection["box"]
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (0,200,255), 2)
                    cv2.putText(frame, f"yaw {yaw:.0f} pitch {pitch:.0f}", (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,200,255), 2)
                else:
                    self.enroll_instruction.setText("Para cadastrar, mantenha somente uma pessoa visível na câmera.")
            elif self.recognition_enabled and self.embeddings is not None:
                self.ensure_engine()
                detections = self.engine.detect(frame)
                if self.future is None and now - self.last_identity_check >= self.identity_interval.value():
                    self.last_identity_check = now
                    if detections:
                        # Reconhece cada rosto, mas só envia o recorte correspondente ao perfil para emoções.
                        crops = [d["crop"] for d in detections]
                        boxes = [d["box"] for d in detections]
                        self.future = self.executor.submit(self.identify_any, crops, boxes)
                        self.future_kind = "identity"
                    else:
                        self.target_present = False; self.last_box = None
                if self.target_present and self.last_box:
                    tracked = self.closest_detection(detections, self.last_box)
                    if tracked is None:
                        self.target_present = False; self.last_box = None; self.target_crop = None
                    else:
                        self.last_box = tracked["box"]
                        self.target_crop = tracked["crop"]
                if self.target_present and self.last_box:
                    x,y,w,h = self.last_box
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (0,200,0), 3)
                    cv2.putText(frame, "PESSOA CADASTRADA", (x,y-12), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,200,0), 2)
                    interval = 1.0 / self.emotion_fps.value() if self.music.is_playing() else self.emotion_interval.value()
                    if now - self.last_emotion_check >= interval and self.future is None:
                        # O crop é localizado pela identidade no frame atual, nunca pelo primeiro rosto.
                        selected = self.target_crop
                        if selected is not None:
                            self.last_emotion_check = now
                            self.future = self.executor.submit(self.engine.analyze_emotion, selected.copy())
                            self.future_kind = "emotion"
                else:
                    cv2.putText(frame, "Aguardando pessoa cadastrada", (20,50), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,180,255), 2)
            elif not self.enrolling:
                cv2.putText(frame, "Reconhecimento pausado", (20,50), cv2.FONT_HERSHEY_SIMPLEX, .8, (220,220,220), 2)
        except Exception as exc:
            self.status.setText(f"Erro: {exc}")
        # Ao terminar uma faixa, calcula a média das emoções observadas durante
        # a reprodução e escolhe a próxima faixa pela emoção predominante.
        playing_now = self.music.is_playing()
        if self.music_was_playing and not playing_now:
            averages = self.music.average(self.music.samples)
            self.music.samples.clear()
            if averages:
                dominant = max(averages, key=averages.get)
                self.last_emotion = ROTULOS.get(dominant, dominant)
                self.last_confidence = float(averages[dominant])
                try:
                    next_track = self.music.play_for_emotion(dominant)
                    if next_track:
                        self.status.setText(f"Média da faixa: {self.last_emotion} | Próxima: {next_track.name}")
                except RuntimeError as exc:
                    self.status.setText(str(exc))
        self.music_was_playing = self.music.is_playing()

        cv2.putText(frame, f"Emocao: {self.last_emotion} ({self.last_confidence:.0f}%)", (20, frame.shape[0]-25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if not self.enrolling and self.recognition_enabled:
            self.status.setText(f"Identidade: {'confirmada' if self.target_present else 'não localizada'} | Emoção: {self.last_emotion} | Música: {'tocando' if self.music.is_playing() else 'aguardando'}")

    def make_enrollment_sample(self, pose, crop):
        vector = self.engine.embedding(crop)
        return pose, crop, vector

    def identify_any(self, crops, boxes):
        threshold = self.threshold_spin.value()
        best = (False, 1.0, None, None)
        for crop, box in zip(crops, boxes):
            try:
                found, distance = self.engine.identify(crop, self.embeddings, threshold)
            except Exception:
                continue
            if distance < best[1]: best = (found, distance, box, crop)
        return best

    @staticmethod
    def closest_detection(detections, previous_box):
        if not detections:
            return None
        px, py, pw, ph = previous_box
        pcx, pcy = px + pw / 2, py + ph / 2
        # Associação simples por proximidade do centro e tamanho; a identidade
        # completa continua sendo revalidada no intervalo configurado.
        def score(item):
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
        self.timer.stop()
        if self.cap is not None: self.cap.release()
        self.music.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow(); window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
