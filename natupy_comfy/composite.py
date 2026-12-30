"""1x native-resolution Stage-2 compositing with ROI-local boundary-ring low-frequency color matching."""

from __future__ import annotations

import cv2
import numpy as np

_MAX_VAE_SPATIAL_ROUND_PX = 16


def _normalize_mask(mask: np.ndarray, b: int, h: int, w: int) -> np.ndarray:
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 2:
        m = np.repeat(m[None, ...], b, axis=0)
    elif m.ndim == 4 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim != 3:
        raise ValueError(f"Expected composite_mask shape (B, H, W) or (H, W), got {m.shape}.")
    if m.shape[0] == 1 and b > 1:
        m = np.repeat(m, b, axis=0)
    elif m.shape[0] < b:
        pad = np.zeros((b - m.shape[0], m.shape[1], m.shape[2]), dtype=np.float32)
        m = np.concatenate([m, pad], axis=0)
    elif m.shape[0] > b:
        m = m[:b]
    if m.shape[1] != h or m.shape[2] != w:
        resized = np.empty((b, h, w), dtype=np.float32)
        for t in range(b):
            resized[t] = cv2.resize(m[t], (w, h), interpolation=cv2.INTER_LINEAR)
        m = resized
    return np.clip(m, 0.0, 1.0)


def composite_stage2_frames(
    base_images: np.ndarray,
    stage2_images: np.ndarray,
    composite_mask: np.ndarray,
    *,
    color_match: bool = True,
    ring_radius_px: int = 16,
) -> np.ndarray:
    """Composite Stage-2 repaired frames onto base_images at 1x native resolution.

    - Restricts ring dilation & low-frequency blur strictly to the tight mask bounding box (low RAM & fast).
    - When stage2_images has fewer frames than base_images (e.g. VAE stride rounding), composites frames
      0..b_s2-1 and keeps the original base_images tail untouched (never freezes/repeats the last frame).
    - Rejects large unexpected spatial mismatches (> 16 px VAE rounding tolerance) with a clear ValueError.
    - Preserves background and occluder pixels (where composite_mask == 0) bit-identically untouched.
    """
    base = np.asarray(base_images, dtype=np.float32)
    s2 = np.asarray(stage2_images, dtype=np.float32)
    if base.ndim == 3:
        base = base[None, ...]
    if s2.ndim == 3:
        s2 = s2[None, ...]
    if base.ndim != 4 or base.shape[-1] < 3:
        raise ValueError(f"Expected base_images shape (B, H, W, 3), got {base.shape}.")
    if s2.ndim != 4 or s2.shape[-1] < 3:
        raise ValueError(f"Expected stage2_images shape (B, H, W, 3), got {s2.shape}.")

    base = np.clip(base[..., :3], 0.0, 1.0)
    s2 = np.clip(s2[..., :3], 0.0, 1.0)
    b, h, w, _ = base.shape
    b_s2, h_s2, w_s2, _ = s2.shape

    if abs(h_s2 - h) > _MAX_VAE_SPATIAL_ROUND_PX or abs(w_s2 - w) > _MAX_VAE_SPATIAL_ROUND_PX:
        raise ValueError(
            f"stage2_images spatial shape ({h_s2}x{w_s2}) differs from base_images ({h}x{w}) "
            f"by more than {_MAX_VAE_SPATIAL_ROUND_PX} px VAE rounding tolerance."
        )

    mask = _normalize_mask(composite_mask, b, h, w)
    out = base.copy()
    n_comp = min(b, b_s2)

    rad = max(2, int(ring_radius_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))

    for t in range(n_comp):
        m_t = mask[t]
        ys, xs = np.nonzero(m_t > 1e-4)
        if len(ys) == 0:
            continue

        # Tight padded ROI around active mask (avoids full-frame dilation & blur!)
        pad = rad + 12
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + 1 + pad)

        s2_t = s2[t]
        if h_s2 != h or w_s2 != w:
            s2_t = cv2.resize(s2_t, (w, h), interpolation=cv2.INTER_LINEAR)

        base_roi = base[t, y0:y1, x0:x1]
        s2_roi = s2_t[y0:y1, x0:x1]
        m_roi = m_t[y0:y1, x0:x1]

        matched_roi = s2_roi
        if color_match:
            active = (m_roi > 0.05).astype(np.uint8)
            dilated = cv2.dilate(active, kernel)
            ring = (dilated > 0) & (m_roi < 0.05)
            if int(ring.sum()) >= 32:
                base_lf = cv2.GaussianBlur(base_roi, (0, 0), sigmaX=3.0, sigmaY=3.0)
                s2_lf = cv2.GaussianBlur(s2_roi, (0, 0), sigmaX=3.0, sigmaY=3.0)
                b_ring = base_lf[ring]
                s_ring = s2_lf[ring]

                b_mean = np.mean(b_ring, axis=0)
                s_mean = np.mean(s_ring, axis=0)
                b_std = np.std(b_ring, axis=0)
                s_std = np.std(s_ring, axis=0)

                gain = np.ones(3, dtype=np.float32)
                for c in range(3):
                    if float(s_std[c]) >= 0.012 and float(b_std[c]) >= 0.012:
                        gain[c] = float(np.clip(b_std[c] / max(float(s_std[c]), 1e-4), 0.72, 1.38))

                matched_roi = np.clip(
                    (s2_roi - s_mean[None, None, :]) * gain[None, None, :] + b_mean[None, None, :],
                    0.0,
                    1.0,
                )

        m3 = m_roi[..., None]
        comp_roi = base_roi * (1.0 - m3) + matched_roi * m3
        out[t, y0:y1, x0:x1] = np.where(m3 > 0.0, np.clip(comp_roi, 0.0, 1.0), base_roi)

    # Frames n_comp..b-1 remain exact original base[n_comp:] untouched!
    return out
