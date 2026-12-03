"""Vorschaubilder fuer die Verarbeitungsansicht.

Pro Aeusserung entsteht ein JPEG, das zeigt, was die Maschine gesehen hat:

* das Originalbild mit den erkannten Gesichtspunkten und der Mund-ROI,
* daneben der 96x96-Ausschnitt, den das Modell tatsaechlich bekommt.

So laesst sich beim Zusehen sofort erkennen, ob die Erkennung greift.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PANEL = 220  # Kantenlaenge des eingeblendeten Mundausschnitts


def mouth_roi(landmarks: np.ndarray, scale: float = 0.62) -> tuple[int, int, int, int]:
    """Quadratische ROI um den Mund, Groesse relativ zum Augenabstand."""
    pts = np.asarray(landmarks, dtype=float)
    if pts.shape[0] < 4:
        h = pts[:, 1]
        cx, cy = float(pts[:, 0].mean()), float(h.mean())
        half = 40.0
    else:
        eye = float(np.linalg.norm(pts[0] - pts[1]))
        cx, cy = pts[3]
        half = max(eye * scale, 12.0)
    return int(cx - half), int(cy - half), int(2 * half), int(2 * half)


def save_preview(
    frame: np.ndarray,
    landmarks: np.ndarray,
    crop_frames: np.ndarray | None,
    out_path: str | Path,
    ref: str = "",
    hyp: str = "",
    asr: str = "",
) -> Path:
    """Ein JPEG mit Frame, Mund-ROI und Modell-Eingabe schreiben."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = frame.copy()

    for point in np.asarray(landmarks) if landmarks is not None else []:
        cv2.circle(img, (int(point[0]), int(point[1])), 3, (0, 255, 0), -1)

    if landmarks is not None:
        x, y, w, h = mouth_roi(landmarks)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 210, 255), 2)
        cv2.putText(img, "Mund-ROI", (max(x, 4), max(y - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 210, 255), 2, cv2.LINE_AA)

    # Modell-Eingabe: mittlerer Crop, gross daneben
    if crop_frames is not None and len(crop_frames) > 0:
        crop = crop_frames[len(crop_frames) // 2]
        crop = np.asarray(crop, dtype=np.uint8)
        if crop.ndim == 3 and crop.shape[2] == 1:
            crop = np.repeat(crop, 3, axis=2)
        crop = cv2.resize(crop, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        h_img, w_img = img.shape[:2]
        x0 = w_img - PANEL - 10
        y0 = 10
        cv2.rectangle(img, (x0 - 4, y0 - 4), (x0 + PANEL + 4, y0 + PANEL + 4), (0, 0, 0), -1)
        img[y0:y0 + PANEL, x0:x0 + PANEL] = crop
        cv2.putText(img, "Modell-Eingabe 96x96", (x0, y0 + PANEL + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    text_lines = [t for t in (f"REF: {ref}", f"ASR: {asr}", f"VSR: {hyp}") if t.split(": ", 1)[1]]
    for i, line in enumerate(text_lines):
        y = img.shape[0] - 12 - (len(text_lines) - 1 - i) * 22
        cv2.putText(img, line[:90], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)

    h_img, w_img = img.shape[:2]
    scale = min(1.0, 960 / max(w_img, 1))
    if scale < 1.0:
        img = cv2.resize(img, (int(w_img * scale), int(h_img * scale)))
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out_path
