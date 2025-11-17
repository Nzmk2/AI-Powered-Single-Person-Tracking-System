import cv2
import time
import gc
import os
import numpy as np
from math import atan2, degrees, sqrt
from collections import deque
from typing import Tuple, List, Optional, Dict
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

class EnhancedSinglePersonTracker:

    def __init__(self, 
                 camera_index: Optional[int] = None,
                 yolo_weights: Optional[str] = None,
                 arduino_port: Optional[str] = None, 
                 baud_rate: int = 9600):
        
        # ---- Konstanta kamera & geometri ----
        self.FOCAL_DIST = 650.0  # px
        self.AVERAGE_PERSON_HEIGHT_CM = 170.0
        self.DISTANCE_THRESHOLD_CM = 200.0

        # ---- Model YOLOv8 ----
        print("Loading YOLOv8 model...")
        
        # ✅ FIX: Smart weight loading
        if yolo_weights is None:
            # Try environment variable first
            yolo_weights = os.getenv("YOLO_WEIGHTS")
            
            # If still None, use default
            if yolo_weights is None:
                yolo_weights = "yolov8n.pt"
                print("⚠️ No YOLO_WEIGHTS specified, using default: yolov8n.pt")
        
        print(f"📦 Model path: {yolo_weights}")
        
        # Validate file exists
        if not os.path.isfile(yolo_weights):
            raise FileNotFoundError(
                f"❌ YOLO weights not found: {yolo_weights}\n"
                f"   Please check:\n"
                f"   1. File exists at the path\n"
                f"   2. YOLO_WEIGHTS in .env is correct\n"
                f"   3. Path format is correct (use forward slash: E:/path/to/file.pt)"
            )
        
        self.model = YOLO(yolo_weights)
        self.yolo_weights_path = yolo_weights  # Store for reference

        # ---- DeepSORT ----
        self.tracker = DeepSort(
            max_age=8,
            n_init=3,
            max_iou_distance=0.7,
            max_cosine_distance=0.25,
            nn_budget=200,
            embedder="mobilenet",
            half=False,
            bgr=True
        )

        # ---- Param deteksi ----
        self.MIN_DETECTION_CONFIDENCE = 0.35
        self.MIN_BOX_AREA = 900
        self.input_size = 416
        self.skip_detection_frames = 1

        # ---- State tracking ----
        self.frame_count = 0
        self.target_person: Optional[Dict] = None
        self.target_feature_bank: List[np.ndarray] = []
        self.feature_proto: Optional[np.ndarray] = None
        self.proto_momentum = 0.85

        self.similarity_accept = 0.88
        self.similarity_loose = 0.82
        self.target_last_seen_position: Optional[List[int]] = None
        self.target_absent_frames = 0
        self.distance_to_target = -1.0

        # ---- Motion model sederhana ----
        self.center_history = deque(maxlen=12)
        self.motion_gate_px = 80
        self.motion_gate_growth = 18

        # ---- Lock & anti-switch ----
        self.lock_grace_frames = 50
        self.lock_until_frame = -1
        self.hard_lock = False

        # ---- Monitoring performa ----
        self.detection_times = deque(maxlen=30)
        self.tracking_times = deque(maxlen=30)

        # ---- Kriteria pemilihan awal target ----
        self.target_selection_criteria = {
            'center_preference': 0.35,
            'size_preference': 0.25,
            'confidence_preference': 0.20,
            'consistency_preference': 0.20
        }
        
        # ✅ FIX: Initialize section tracking
        self._last_section = None
        
        # Store camera index
        self.camera_index = camera_index
        
        print("✅ Enhanced Single Person Tracker initialized.")
        print(f"   Model: {os.path.basename(yolo_weights)}")

    # ===================== Fitur Appearance =====================
    def _extract_appearance_features(self, frame: np.ndarray, bbox: List[int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return np.array([], dtype=np.float32)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return np.array([], dtype=np.float32)

        try:
            roi = cv2.resize(roi, (64, 128))
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180])
            hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256])
            hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256])
            hist_h = cv2.normalize(hist_h, hist_h).flatten()
            hist_s = cv2.normalize(hist_s, hist_s).flatten()
            hist_v = cv2.normalize(hist_v, hist_v).flatten()
            feat = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
            n = np.linalg.norm(feat) + 1e-6
            feat = feat / n
            return feat
        except Exception:
            return np.array([], dtype=np.float32)

    @staticmethod
    def _feature_similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a.size == 0 or b.size == 0:
            return 0.0
        return float(np.clip(np.dot(a, b), 0.0, 1.0))

    def _update_proto(self, new_feat: np.ndarray):
        if new_feat.size == 0:
            return
        if self.feature_proto is None:
            self.feature_proto = new_feat.copy()
        else:
            self.feature_proto = (self.proto_momentum * self.feature_proto +
                                  (1.0 - self.proto_momentum) * new_feat)
            self.feature_proto /= (np.linalg.norm(self.feature_proto) + 1e-6)

    # ===================== Skoring pemilihan target awal =====================
    def _calculate_enhanced_target_score(self, detection: dict, frame_center: Tuple[int, int], frame: np.ndarray) -> float:
        x1, y1, x2, y2 = detection['bbox']
        confidence = detection['confidence']

        det_cx = (x1 + x2) * 0.5
        det_cy = (y1 + y2) * 0.5

        center_dist = sqrt((det_cx - frame_center[0])**2 + (det_cy - frame_center[1])**2)
        max_dist = sqrt((frame_center[0])**2 + (frame_center[1])**2)
        center_score = 1.0 - (center_dist / (max_dist + 1e-6))

        bbox_area = max(1, (x2 - x1) * (y2 - y1))
        frame_area = frame_center[0] * frame_center[1] * 4
        size_score = min(1.0, bbox_area / (frame_area * 0.15 + 1e-6))

        confidence_score = np.clip(confidence, 0.0, 1.0)

        consistency_score = 0.0
        if self.target_feature_bank:
            cur_feat = self._extract_appearance_features(frame, detection['bbox'])
            if cur_feat.size > 0:
                sims = [self._feature_similarity(cur_feat, f) for f in self.target_feature_bank[-10:]]
                if sims:
                    consistency_score = max(sims)

        if self.target_last_seen_position is not None:
            last = self.target_last_seen_position
            last_cx = 0.5 * (last[0] + last[2])
            last_cy = 0.5 * (last[1] + last[3])
            pos_dist = sqrt((det_cx - last_cx)**2 + (det_cy - last_cy)**2)
            max_movement = 0.25 * max_dist
            position_score = max(0.0, 1.0 - (pos_dist / (max_movement + 1e-6)))
            consistency_score = max(consistency_score, position_score * 0.8)

        w = self.target_selection_criteria
        return (w['center_preference'] * center_score +
                w['size_preference'] * size_score +
                w['confidence_preference'] * confidence_score +
                w['consistency_preference'] * consistency_score)

    # ===================== Deteksi YOLO =====================
    def _detect_persons_yolov8(self, frame: np.ndarray) -> List[dict]:
        t0 = time.time()
        results = self.model(
            frame,
            imgsz=self.input_size,
            conf=self.MIN_DETECTION_CONFIDENCE,
            iou=0.45,
            classes=[0],
            verbose=False
        )
        detections = []
        r0 = results[0]
        if r0.boxes is not None and len(r0.boxes) > 0:
            boxes = r0.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i].astype(int)
                c = float(confs[i])

                w = max(1, x2 - x1)
                h = max(1, y2 - y1)
                area = w * h
                aspect = h / float(w)

                if area >= self.MIN_BOX_AREA and 1.2 <= aspect <= 4.5:
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': c,
                        'area': area,
                        'aspect_ratio': aspect
                    })

        self.detection_times.append(time.time() - t0)
        return detections

    # ===================== IoU =====================
    @staticmethod
    def _bbox_overlap(b1: List[int], b2: List[float]) -> float:
        x1_1, y1_1, x2_1, y2_1 = b1
        x1_2, y1_2, x2_2, y2_2 = b2
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        inter = (xi2 - xi1) * (yi2 - yi1)
        a1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        a2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        return inter / float(a1 + a2 - inter + 1e-6)

    # ===================== Motion utils =====================
    @staticmethod
    def _bbox_center(b: List[int]) -> Tuple[float, float]:
        return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)

    def _predict_next_center(self) -> Optional[Tuple[float, float]]:
        if len(self.center_history) < 3:
            return None
        deltas = []
        for i in range(1, len(self.center_history)):
            x0, y0 = self.center_history[i - 1]
            x1, y1 = self.center_history[i]
            deltas.append((x1 - x0, y1 - y0))
        dx = float(np.mean([d[0] for d in deltas]))
        dy = float(np.mean([d[1] for d in deltas]))
        x_last, y_last = self.center_history[-1]
        return (x_last + dx, y_last + dy)

    # ===================== Update DeepSORT + logika single-person =====================
    def _update_enhanced_tracking(self, detections: List[dict], frame: np.ndarray):
        t0 = time.time()

        ds_dets = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            w, h = x2 - x1, y2 - y1
            ds_dets.append(([x1, y1, w, h], det['confidence'], 'person'))

        tracks = self.tracker.update_tracks(ds_dets, frame=frame)
        confirmed = [t for t in tracks if t.is_confirmed()]

        # ==== Target belum ada → pilih pertama (stabil) ====
        if self.target_person is None:
            if detections:
                fc = (frame.shape[1] // 2, frame.shape[0] // 2)
                best_det, best_score = None, 0.0
                for det in detections:
                    score = self._calculate_enhanced_target_score(det, fc, frame)
                    if score > best_score:
                        best_score, best_det = score, det

                if best_det:
                    for tr in confirmed:
                        ltrb = tr.to_ltrb()
                        if self._bbox_overlap(best_det['bbox'], ltrb) > 0.4:
                            self.target_person = {
                                'track_id': tr.track_id,
                                'track': tr,
                                'detection': best_det,
                                'first_seen_frame': self.frame_count,
                                'bbox': [int(x) for x in ltrb]
                            }
                            init_feat = self._extract_appearance_features(frame, best_det['bbox'])
                            if init_feat.size > 0:
                                self.target_feature_bank.append(init_feat)
                                self._update_proto(init_feat)
                            self.target_last_seen_position = self.target_person['bbox']
                            self.target_absent_frames = 0

                            # lock keras
                            self.lock_until_frame = self.frame_count + self.lock_grace_frames
                            self.hard_lock = True

                            cx, cy = self._bbox_center(self.target_person['bbox'])
                            self.center_history.clear()
                            self.center_history.append((cx, cy))
                            print(f"New target selected: ID {tr.track_id} (score: {best_score:.3f})")
                            break

            self.tracking_times.append(time.time() - t0)
            return

        # ==== Target sudah ada → pertahankan identitas ====
        found = False

        # 1) Pertahankan via ID yang sama
        for tr in confirmed:
            if tr.track_id == self.target_person.get('track_id'):
                ltrb = tr.to_ltrb()
                self.target_person['track'] = tr
                self.target_person['bbox'] = [int(x) for x in ltrb]
                self.target_last_seen_position = self.target_person['bbox']
                self.target_absent_frames = 0

                cur_feat = self._extract_appearance_features(frame, self.target_person['bbox'])
                if cur_feat.size > 0:
                    self.target_feature_bank.append(cur_feat)
                    if len(self.target_feature_bank) > 60:
                        self.target_feature_bank.pop(0)
                    self._update_proto(cur_feat)

                cx, cy = self._bbox_center(self.target_person['bbox'])
                self.center_history.append((cx, cy))

                found = True
                break

        # 2) ReID if necessary
        if not found:
            best = None
            best_score = -1.0

            pred_center = self._predict_next_center()
            if pred_center is None:
                if self.target_last_seen_position is not None:
                    pred_center = self._bbox_center(self.target_last_seen_position)
            if pred_center is None and self.target_person.get('bbox'):
                pred_center = self._bbox_center(self.target_person['bbox'])

            base_gate = self.motion_gate_px
            extra = (self.target_absent_frames // 10) * self.motion_gate_growth
            gate_radius = base_gate + extra

            for det in detections:
                iou_last = 0.0
                if self.target_last_seen_position is not None:
                    iou_last = self._bbox_overlap(det['bbox'], self.target_last_seen_position)

                feat = self._extract_appearance_features(frame, det['bbox'])
                sim_proto = self._feature_similarity(feat, self.feature_proto) if self.feature_proto is not None else 0.0
                sim_bank_max = 0.0
                sim_bank_mean = 0.0
                if self.target_feature_bank:
                    sims = [self._feature_similarity(feat, f) for f in self.target_feature_bank[-20:]]
                    if sims:
                        sim_bank_max = max(sims)
                        sim_bank_mean = float(np.mean(sims))

                motion_score = 0.0
                if pred_center is not None:
                    det_cx, det_cy = self._bbox_center(det['bbox'])
                    dx = det_cx - pred_center[0]
                    dy = det_cy - pred_center[1]
                    dist = sqrt(dx*dx + dy*dy)
                    if dist <= gate_radius:
                        motion_score = 1.0 - (dist / (gate_radius + 1e-6))
                    else:
                        motion_score = np.exp(-(dist - gate_radius) / max(1.0, gate_radius))

                time_penalty = 1.0 / (1.0 + 0.06 * self.target_absent_frames)

                last_box = self.target_last_seen_position or self.target_person.get('bbox')
                size_score = 1.0
                if last_box is not None:
                    lw = max(1, last_box[2] - last_box[0])
                    lh = max(1, last_box[3] - last_box[1])
                    cw = max(1, det['bbox'][2] - det['bbox'][0])
                    ch = max(1, det['bbox'][3] - det['bbox'][1])
                    scale = cw * ch / float(lw * lh)
                    size_score = np.exp(-abs(np.log(scale + 1e-6)))

                w_ap_proto = 0.55
                w_ap_bank  = 0.15
                w_iou      = 0.12
                w_motion   = 0.13
                w_size     = 0.05

                composite = (
                    w_ap_proto * sim_proto +
                    w_ap_bank  * (0.7 * sim_bank_max + 0.3 * sim_bank_mean) +
                    w_iou      * iou_last +
                    w_motion   * motion_score +
                    w_size     * size_score
                )
                composite *= time_penalty

                thr = self.similarity_accept
                if self.frame_count <= self.lock_until_frame or self.hard_lock:
                    thr = max(thr, 0.90)
                    if iou_last < 0.10 and motion_score < 0.2:
                        composite = -1

                if self.target_absent_frames >= 20:
                    thr = self.similarity_loose

                if composite > best_score and (sim_proto >= thr or sim_bank_max >= thr):
                    best_score = composite
                    best = det

            if best is not None:
                for tr in confirmed:
                    ltrb = tr.to_ltrb()
                    if self._bbox_overlap(best['bbox'], ltrb) > 0.4:
                        old_id = self.target_person.get('track_id')
                        self.target_person['track_id'] = tr.track_id
                        self.target_person['track'] = tr
                        self.target_person['detection'] = best
                        self.target_person['bbox'] = [int(x) for x in ltrb]
                        self.target_last_seen_position = self.target_person['bbox']
                        self.target_absent_frames = 0

                        cur_feat = self._extract_appearance_features(frame, best['bbox'])
                        if cur_feat.size > 0:
                            self.target_feature_bank.append(cur_feat)
                            if len(self.target_feature_bank) > 60:
                                self.target_feature_bank.pop(0)
                            self._update_proto(cur_feat)

                        cx, cy = self._bbox_center(self.target_person['bbox'])
                        self.center_history.append((cx, cy))

                        self.hard_lock = False
                        found = True
                        if old_id != tr.track_id:
                            print(f"Target re-identified: {old_id} -> {tr.track_id} | score={best_score:.3f}")
                        break

        if not found:
            is_active = any(tr.track_id == self.target_person.get('track_id') for tr in tracks)
            if not is_active:
                self.target_person['track'] = None
                self.target_absent_frames += 1
                if self.target_absent_frames == 1:
                    print("Target track lost. Transitioning to 'ABSENT' state.")

        self.tracking_times.append(time.time() - t0)

    # ===================== Geometri sudut & jarak =====================
    def calculate_alpha_angle(self, frame_center: Tuple[int, int], box_center: Tuple[int, int]) -> float:
        dx = box_center[0] - frame_center[0]
        return degrees(atan2(dx, self.FOCAL_DIST))

    def _calculate_distance_to_person(self, bbox: List[int]) -> float:
        y1, y2 = bbox[1], bbox[3]
        h_pix = max(1, y2 - y1)
        return (self.AVERAGE_PERSON_HEIGHT_CM * self.FOCAL_DIST) / float(h_pix)

    # ===================== Siklus per-frame =====================
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        self.frame_count += 1
        H, W = frame.shape[:2]
        frame_center = (W // 2, H // 2)

        # Deteksi berkala (hemat CPU)
        if self.frame_count % (self.skip_detection_frames + 1) == 0:
            dets = self._detect_persons_yolov8(frame)
            self._update_enhanced_tracking(dets, frame)

        # Estimasi jarak
        if self.target_person and self.target_person.get('bbox'):
            self.distance_to_target = self._calculate_distance_to_person(self.target_person['bbox'])
        else:
            self.distance_to_target = -1.0

        # Gambar overlay (no Arduino I/O)
        self._draw_enhanced_results(frame, frame_center)
        return frame

    # ====================== Hasil & overlay =====================
    def _draw_enhanced_results(self, frame: np.ndarray, frame_center: Tuple[int, int]):
        H, W = frame.shape[:2]

        # Draw section dividers (LEFT | CENTER | RIGHT)
        section_w = W // 3
        cv2.line(frame, (section_w, 0), (section_w, H), (255, 255, 255), 1)
        cv2.line(frame, (section_w * 2, 0), (section_w * 2, H), (255, 255, 255), 1)

        # Crosshair
        cv2.line(frame, (frame_center[0] - 25, frame_center[1]),
                 (frame_center[0] + 25, frame_center[1]), (255, 255, 255), 1)
        cv2.line(frame, (frame_center[0], frame_center[1] - 25),
                 (frame_center[0], frame_center[1] + 25), (255, 255, 255), 1)

        new_section = None

        if self.target_person is not None:
            if self.target_absent_frames == 0 and self.target_person.get('track') is not None:
                ltrb = self.target_person['track'].to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)
                bx, by = (x1 + x2) // 2, (y1 + y2) // 2

                # Determine section
                if bx < section_w:
                    new_section = "LEFT"
                elif bx > (section_w * 2):
                    new_section = "RIGHT"
                else:
                    new_section = "CENTER"

                # If section changed → log
                if new_section != self._last_section:
                    print(f"Section changed: {self._last_section} → {new_section}")
                    self._last_section = new_section

                alpha = self.calculate_alpha_angle(frame_center, (bx, by))
                dist_text = f"Dist: {self.distance_to_target:.0f} cm" if self.distance_to_target > 0 else "Dist: N/A"

                color = (0, 255, 0)
                if self.distance_to_target > 0 and self.distance_to_target <= self.DISTANCE_THRESHOLD_CM:
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (bx, by), 8, color, -1)
                cv2.line(frame, frame_center, (bx, by), color, 1)

                frames_tracked = self.frame_count - self.target_person.get('first_seen_frame', 0)
                label = f"TARGET ID:{self.target_person['track_id']} | {new_section} | a={alpha:.1f}° | {dist_text} | Frames:{frames_tracked}"
                self._put_label_box(frame, label, (10, 24), (60, 255, 60))
            else:
                # Target lost: clear section
                if self._last_section is not None:
                    print("Target lost - clearing section")
                    self._last_section = None

                color = (0, 165, 255)
                if self.target_last_seen_position:
                    x1, y1, x2, y2 = self.target_last_seen_position
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    last_cx, last_cy = (x1 + x2)//2, (y1 + y2)//2
                    base_gate = self.motion_gate_px
                    extra = (self.target_absent_frames // 10) * self.motion_gate_growth
                    gate_radius = base_gate + extra
                    cv2.circle(frame, (int(last_cx), int(last_cy)), int(gate_radius), (0, 200, 255), 1)

                label = f"TARGET ABSENT | Missing: {self.target_absent_frames}f | IDENTITY LOCKED"
                self._put_label_box(frame, label, (10, 24), (0, 255, 255))
        else:
            self._put_label_box(frame, "SEARCHING FOR TARGET", (10, 24), (0, 255, 255))

        # Performa deteksi
        if len(self.detection_times) > 0:
            avg_det = sum(self.detection_times) / len(self.detection_times)
            det_fps = 1.0 / avg_det if avg_det > 0 else 0.0
        else:
            det_fps = 0.0

        status = "ACTIVE" if (self.target_person and self.target_absent_frames == 0) else \
                 ("MAINTAINING" if self.target_person else "SEARCHING")

        info_lines = [
            f"Detection FPS: {det_fps:.1f}",
            f"Frame: {self.frame_count} | Skip: 1/{self.skip_detection_frames + 1}",
            f"Status: {status}",
            f"Identity Feats: {len(self.target_feature_bank)}",
            f"Gate(px): {self.motion_gate_px}+{self.motion_gate_growth}/10f",
            f"Section: {self._last_section or 'NONE'}"
        ]
        for i, line in enumerate(info_lines):
            cv2.putText(frame, line, (W - 420, 30 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if status == "ACTIVE" else (255, 255, 0), 1)

        help_lines = [
            "ESC: Exit | R: Reset target | SPACE: Force new target",
            " +/-: Adjust detection rate | N: imgsz- | M: imgsz+"
        ]
        for i, line in enumerate(help_lines):
            cv2.putText(frame, line, (10, H - 40 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    @staticmethod
    def _put_label_box(frame: np.ndarray, text: str, org: Tuple[int, int], color=(0, 255, 0)):
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.6
        th = 2
        (tw, thh), _ = cv2.getTextSize(text, font, fs, th)
        x, y = org
        cv2.rectangle(frame, (x - 5, y - 20), (x - 5 + tw + 10, y + 6), color, -1)
        cv2.putText(frame, text, (x, y), font, fs, (0, 0, 0), th, lineType=cv2.LINE_AA)

    # ===================== Kontrol =====================
    def reset_target(self):
        if self.target_person:
            print(f"Manually resetting target ID {self.target_person['track_id']} and clearing {len(self.target_feature_bank)} features")
        self.target_person = None
        self.target_absent_frames = 0
        self.target_feature_bank.clear()
        self.feature_proto = None
        self.center_history.clear()
        self.target_last_seen_position = None
        self.distance_to_target = -1.0
        self.lock_until_frame = -1
        self.hard_lock = False
        self._last_section = None
        print("Target identity reset - ready for new selection")

    def force_new_target(self):
        if self.target_person:
            print(f"Forcing new target selection (current: ID {self.target_person['track_id']})")
        self.target_person = None
        self.target_absent_frames = 0
        self.distance_to_target = -1.0
        self.feature_proto = None
        self.center_history.clear()
        self.lock_until_frame = -1
        self.hard_lock = False
        self._last_section = None
        print("Ready to select new target")

    def adjust_detection_rate(self, increase: bool = True):
        if increase and self.skip_detection_frames > 0:
            self.skip_detection_frames -= 1
        elif not increase and self.skip_detection_frames < 8:
            self.skip_detection_frames += 1
        print(f"Detection rate: 1/{self.skip_detection_frames + 1} frames")

    def adjust_imgsz(self, increase: bool = True):
        step = 32
        if increase:
            self.input_size = min(640, self.input_size + step)
        else:
            self.input_size = max(256, self.input_size - step)
        print(f"YOLO imgsz set to: {self.input_size}")

    # ===== Cleanup =====
    def cleanup(self):
        gc.collect()
        print("Enhanced tracker cleanup completed")

    # ===== Snapshot for server → Pi messaging =====
    def get_result_snapshot(self, frame: np.ndarray) -> dict:
        status = "SEARCHING"
        if self.target_person:
            status = "ACTIVE" if self.target_absent_frames == 0 else "ABSENT"

        section = self._last_section if self._last_section else "NONE"
        distance_cm = float(self.distance_to_target) if self.distance_to_target >= 0 else -1.0

        alpha_deg = None
        target_id = None
        bbox = None

        if (self.target_person and
            self.target_absent_frames == 0 and
            self.target_person.get('track') is not None):
            ltrb = self.target_person['track'].to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            bx = (x1 + x2) // 2
            by = (y1 + y2) // 2
            H, W = frame.shape[:2]
            frame_center = (W // 2, H // 2)
            alpha_deg = self.calculate_alpha_angle(frame_center, (bx, by))
            target_id = self.target_person.get('track_id')

        return {
            "status": status,
            "section": section,
            "alpha_deg": alpha_deg,
            "distance_cm": distance_cm,
            "target_id": target_id,
            "confidence": None,
            "absent_frames": int(self.target_absent_frames),
            "lock": bool(self.hard_lock or (self.frame_count <= self.lock_until_frame)),
            "notes": "OK",
        }

def main():
    print("AI Model Running")

if __name__ == "__main__":
    main()