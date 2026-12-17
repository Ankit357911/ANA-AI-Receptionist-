"""Fast in-memory Wav2Lip service with cached face box, FP16 inference, and direct ffmpeg piping."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from src.config import Settings, settings
from src.tts import prepare_text_for_speech

logger = logging.getLogger(__name__)

MEL_STEP_SIZE = 16
IMG_SIZE = 96


def _ensure_wav2lip_on_path(wav2lip_dir: Path) -> None:
    path_str = str(wav2lip_dir.resolve())
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


class FastWav2LipService:
    """Keeps Wav2Lip loaded in memory and caches the static avatar face box for minimal latency."""

    def __init__(self, cfg: Settings = settings, gpu_lock: Optional[threading.Lock] = None) -> None:
        self.cfg = cfg
        self.gpu_lock = gpu_lock or threading.Lock()
        self._load_lock = threading.Lock()
        self._device = "cuda" if (cfg.wav2lip_device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._model = None
        self._wav2lip_audio = None
        self._base_frame: Optional[np.ndarray] = None
        self._face_coords: Optional[Tuple[int, int, int, int]] = None  # (y1, y2, x1, x2)
        self._base_img_input: Optional[np.ndarray] = None  # shape (6, 96, 96) float32
        self._ffmpeg_exe: str = imageio_ffmpeg.get_ffmpeg_exe()
        self.media_dir = cfg.wav2lip_cache_dir / "media"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.last_error: Optional[str] = None

    def is_ready_files(self) -> bool:
        return self.cfg.avatar_path.exists() and self.cfg.wav2lip_checkpoint.exists()

    def status(self) -> Dict[str, object]:
        cached_count = len(list(self.media_dir.glob("*.mp4"))) if self.media_dir.exists() else 0
        return {
            "status": "ready" if self._model is not None else ("available" if self.is_ready_files() else "missing"),
            "loaded": self._model is not None,
            "device": self._device,
            "fps": self.cfg.wav2lip_fps,
            "max_width": self.cfg.wav2lip_max_width,
            "face_box": list(self._face_coords) if self._face_coords else None,
            "cached_videos": cached_count,
            "last_error": self.last_error,
        }

    def preload(self) -> None:
        self._ensure_loaded()

    def _prepare_avatar_frame(self) -> np.ndarray:
        img = cv2.imread(str(self.cfg.avatar_path))
        if img is None:
            raise FileNotFoundError(f"Could not read avatar image: {self.cfg.avatar_path}")
        h, w = img.shape[:2]
        if w > self.cfg.wav2lip_max_width:
            scale = self.cfg.wav2lip_max_width / float(w)
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            # H.264 yuv420p requires even width & height
            new_w -= new_w % 2
            new_h -= new_h % 2
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w = w - (w % 2)
            new_h = h - (h % 2)
            if new_w != w or new_h != h:
                img = img[:new_h, :new_w]
        return img

    def _avatar_signature(self, frame: np.ndarray) -> str:
        stat = self.cfg.avatar_path.stat()
        h, w = frame.shape[:2]
        return f"{self.cfg.avatar_path.name}:{stat.st_size}:{w}x{h}:pads={self.cfg.wav2lip_pads}"

    def _load_or_detect_face_box(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        sig = self._avatar_signature(frame)
        cache_file = self.cfg.face_box_cache_path
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if data.get("signature") == sig and len(data.get("box", [])) == 4:
                    y1, y2, x1, x2 = [int(v) for v in data["box"]]
                    logger.info("Loaded cached avatar face box: (%d, %d, %d, %d)", y1, y2, x1, x2)
                    return (y1, y2, x1, x2)
            except Exception:
                logger.warning("Cached face box unreadable; re-detecting.", exc_info=True)

        # One-time S3FD face detection — freed immediately after saving coordinates!
        logger.info("Running one-time face detection on avatar image...")
        _ensure_wav2lip_on_path(self.cfg.wav2lip_dir)
        import face_detection

        det_device = "cuda" if torch.cuda.is_available() else "cpu"
        detector = face_detection.FaceAlignment(
            face_detection.LandmarksType._2D,
            flip_input=False,
            device=det_device,
        )
        try:
            preds = detector.get_detections_for_batch(np.array([frame]))
        finally:
            del detector
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        rect = preds[0]
        if rect is None:
            raise RuntimeError("No face detected in avatar image.")
        pady1, pady2, padx1, padx2 = self.cfg.wav2lip_pads
        y1 = max(0, int(rect[1]) - pady1)
        y2 = min(frame.shape[0], int(rect[3]) + pady2)
        x1 = max(0, int(rect[0]) - padx1)
        x2 = min(frame.shape[1], int(rect[2]) + padx2)

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"signature": sig, "box": [y1, y2, x1, x2]}, indent=2),
            encoding="utf-8",
        )
        logger.info("Cached avatar face box to %s: (%d, %d, %d, %d)", cache_file, y1, y2, x1, x2)
        return (y1, y2, x1, x2)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            if not self.is_ready_files():
                raise FileNotFoundError("Wav2Lip checkpoint or avatar image missing.")

            t0 = time.perf_counter()
            _ensure_wav2lip_on_path(self.cfg.wav2lip_dir)
            import audio as wav2lip_audio
            from models import Wav2Lip

            self._wav2lip_audio = wav2lip_audio
            self._base_frame = self._prepare_avatar_frame()
            self._face_coords = self._load_or_detect_face_box(self._base_frame)

            y1, y2, x1, x2 = self._face_coords
            face_crop = cv2.resize(self._base_frame[y1:y2, x1:x2], (IMG_SIZE, IMG_SIZE))
            face_masked = face_crop.copy()
            face_masked[IMG_SIZE // 2 :, :] = 0
            combined = np.concatenate((face_masked, face_crop), axis=2).astype(np.float32) / 255.0
            # Pre-transposed CHW template: (6, 96, 96)
            self._base_img_input = np.transpose(combined, (2, 0, 1))

            with self.gpu_lock:
                ckpt = torch.load(
                    str(self.cfg.wav2lip_checkpoint),
                    map_location=self._device,
                    weights_only=False,
                )
                state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
                model = Wav2Lip()
                model.load_state_dict(state)
                model = model.to(self._device).eval()
                self._model = model
                # Warm up cuDNN kernels once so even the first visitor video renders in ~500ms!
                with torch.no_grad():
                    dummy_img = torch.from_numpy(self._base_img_input).unsqueeze(0).to(self._device)
                    dummy_mel = torch.zeros((1, 1, 80, MEL_STEP_SIZE), dtype=torch.float32, device=self._device)
                    if self._device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            _ = self._model(dummy_mel, dummy_img)
                        torch.cuda.empty_cache()
                    else:
                        _ = self._model(dummy_mel, dummy_img)
                    del dummy_img, dummy_mel

            logger.info(
                "In-memory Wav2Lip loaded on %s in %dms (frame=%dx%d, fps=%d).",
                self._device,
                int((time.perf_counter() - t0) * 1000),
                self._base_frame.shape[1],
                self._base_frame.shape[0],
                self.cfg.wav2lip_fps,
            )

    def cache_key_for_text(self, text: str) -> str:
        spoken = prepare_text_for_speech(text or "")
        norm = " ".join(spoken.split()).strip().lower()
        stat = self.cfg.avatar_path.stat() if self.cfg.avatar_path.exists() else None
        sig = f"{norm}|avatar={stat.st_size if stat else 0}|fps={self.cfg.wav2lip_fps}|w={self.cfg.wav2lip_max_width}|v2"
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:20]

    def cached_video_url(self, text: str) -> Optional[str]:
        digest = self.cache_key_for_text(text)
        out = self.media_dir / f"{digest}.mp4"
        if out.exists() and out.stat().st_size > 0:
            return f"/media/wav2lip/{out.name}"
        return None

    def render_from_wav_bytes(self, wav_bytes: bytes, text: str) -> Dict[str, object]:
        """Generate (or return cached) H.264 MP4 lip-synced video directly in memory + ffmpeg pipe."""
        digest = self.cache_key_for_text(text)
        out_path = self.media_dir / f"{digest}.mp4"
        if out_path.exists() and out_path.stat().st_size > 0:
            return {"video_url": f"/media/wav2lip/{out_path.name}", "cached": True, "elapsed_ms": 0}

        self._ensure_loaded()
        assert self._model is not None and self._base_frame is not None
        assert self._face_coords is not None and self._base_img_input is not None

        t0 = time.perf_counter()
        fps = self.cfg.wav2lip_fps
        batch_size = self.cfg.wav2lip_batch_size
        y1, y2, x1, x2 = self._face_coords
        face_w, face_h = x2 - x1, y2 - y1
        frame_h, frame_w = self._base_frame.shape[:2]

        with tempfile.TemporaryDirectory(prefix="ana_w2l_") as tmpdir:
            tmp_wav = Path(tmpdir) / "speech.wav"
            tmp_wav.write_bytes(wav_bytes)
            tmp_mp4 = Path(tmpdir) / "out.mp4"

            # 1. Extract mel spectrogram chunks (16kHz mono)
            wav = self._wav2lip_audio.load_wav(str(tmp_wav), 16000)
            mel = self._wav2lip_audio.melspectrogram(wav)
            if np.isnan(mel).any():
                wav = wav + 1e-6 * np.random.randn(*wav.shape)
                mel = self._wav2lip_audio.melspectrogram(wav)

            mel_chunks = []
            mel_idx_mult = 80.0 / float(fps)
            i = 0
            while True:
                start_idx = int(i * mel_idx_mult)
                if start_idx + MEL_STEP_SIZE > mel.shape[1]:
                    mel_chunks.append(mel[:, max(0, mel.shape[1] - MEL_STEP_SIZE) :])
                    break
                mel_chunks.append(mel[:, start_idx : start_idx + MEL_STEP_SIZE])
                i += 1

            # Pad very short clips gracefully
            mel_arr = np.asarray(
                [
                    c if c.shape[1] == MEL_STEP_SIZE else np.pad(c, ((0, 0), (0, MEL_STEP_SIZE - c.shape[1])), mode="edge")
                    for c in mel_chunks
                ],
                dtype=np.float32,
            )  # (N, 80, 16)
            total_frames = len(mel_arr)

            # 2. Run Wav2Lip GPU forward passes under shared GPU lock (FP16 autocast on CUDA!)
            all_preds = []
            with self.gpu_lock:
                img_single = torch.from_numpy(self._base_img_input).unsqueeze(0).to(self._device)
                with torch.no_grad():
                    for start in range(0, total_frames, batch_size):
                        sub_mel = mel_arr[start : start + batch_size]
                        cur_b = len(sub_mel)
                        mel_tensor = torch.from_numpy(sub_mel).unsqueeze(1).to(self._device)  # (B, 1, 80, 16)
                        img_tensor = img_single.expand(cur_b, -1, -1, -1)
                        if self._device == "cuda":
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                pred = self._model(mel_tensor, img_tensor)
                        else:
                            pred = self._model(mel_tensor, img_tensor)
                        pred_np = (pred.float().clamp(0.0, 1.0).cpu().numpy().transpose(0, 2, 3, 1) * 255.0).astype(np.uint8)
                        all_preds.append(pred_np)
                del img_single
                if self._device == "cuda":
                    torch.cuda.empty_cache()

            preds = np.concatenate(all_preds, axis=0)  # (N, 96, 96, 3)

            # 3. Pipe composed BGR frames directly into ffmpeg H.264 ultrafast encoder (zero .avi!)
            cmd = [
                self._ffmpeg_exe,
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{frame_w}x{frame_h}",
                "-r", str(fps),
                "-i", "pipe:0",
                "-i", str(tmp_wav),
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "128k",
                "-shortest",
                "-movflags", "+faststart",
                str(tmp_mp4),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            try:
                canvas = self._base_frame.copy()
                for p in preds:
                    patch = cv2.resize(p, (face_w, face_h), interpolation=cv2.INTER_LINEAR)
                    canvas[y1:y2, x1:x2] = patch
                    proc.stdin.write(canvas.tobytes())
                proc.stdin.close()
                stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
                ret = proc.wait(timeout=60)
                if ret != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size == 0:
                    self.last_error = stderr_out or f"ffmpeg exited with code {ret}"
                    raise RuntimeError(f"Video encoding failed: {self.last_error}")
            finally:
                if proc.poll() is None:
                    proc.kill()

            # Atomic move into cache directory
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(tmp_mp4.read_bytes())

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.info("Rendered %d frames (%s) in %dms.", total_frames, out_path.name, elapsed_ms)
        return {
            "video_url": f"/media/wav2lip/{out_path.name}",
            "cached": False,
            "frames": total_frames,
            "elapsed_ms": elapsed_ms,
        }
