"""1x native-resolution Stage-2 compositing with ROI-only CIE Lab ring color transfer and temporal smoothing."""

from __future__ import annotations

import math
import threading

import cv2
import numpy as np

_MAX_VAE_SPATIAL_ROUND_PX = 16
_KERNEL_LOCK = threading.Lock()
_KERNEL_CACHE: dict[int, np.ndarray] = {}


def _ellipse_kernel(k_sz: int) -> np.ndarray:
    k_i = max(1, int(k_sz))
    with _KERNEL_LOCK:
        k = _KERNEL_CACHE.get(k_i)
        if k is None:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_i, k_i))
            _KERNEL_CACHE[k_i] = k
        return k


def _prepare_mask_source(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Validate mask shape lazily without repeating single-frame masks across the full batch."""
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 2:
        return (m[None, ...], 1)
    if m.ndim == 4 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim != 3:
        raise ValueError(f"Expected composite_mask shape (B, H, W) or (H, W), got {m.shape}.")
    return (m, int(m.shape[0]))


def _get_mask_frame(m_src: np.ndarray, m_len: int, t: int, h: int, w: int) -> np.ndarray | None:
    """Fetch a single 2D float32 [0, 1] mask slice for frame t (finite-guarded, zero full-batch repeat)."""
    if m_len == 0:
        return None
    if m_len == 1:
        raw = m_src[0]
    elif t < m_len:
        raw = m_src[t]
    else:
        return None
    if raw.shape[0] != h or raw.shape[1] != w:
        raw_clean = np.where(np.isfinite(raw), np.clip(raw, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
        return np.clip(cv2.resize(raw_clean, (w, h), interpolation=cv2.INTER_LINEAR), np.float32(0.0), np.float32(1.0))
    if not (math.isfinite(float(raw.min())) and math.isfinite(float(raw.max()))):
        return np.where(np.isfinite(raw), np.clip(raw, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
    if float(raw.min()) < 0.0 or float(raw.max()) > 1.0:
        return np.clip(raw, np.float32(0.0), np.float32(1.0))
    return raw


def _dilate_active_fast(active_u8: np.ndarray, rad: int) -> np.ndarray:
    """Fast downscaled morphological dilation (~4x+ faster for large ring radii, preserving thin masks)."""
    rh, rw = active_u8.shape[:2]
    if rad >= 8 and min(rh, rw) >= 32:
        ds = 4 if (rad >= 16 and min(rh, rw) >= 128) else 2
        sw = max(8, rw // ds)
        sh = max(8, rh // ds)
        r_s = max(1, int(round(float(rad) / float(ds))))
        small = cv2.resize(active_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        dil_s = cv2.dilate(np.where(small > 0, np.uint8(255), np.uint8(0)), _ellipse_kernel(2 * r_s + 1))
        return cv2.resize(dil_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return cv2.dilate(active_u8, _ellipse_kernel(2 * rad + 1))


def _rgb_pixels_to_lab(rgb_n3: np.ndarray) -> np.ndarray:
    """Convert an (N, 3) float32 [0, 1] RGB pixel list to CIE Lab in safe OpenCV row chunks."""
    n = int(rgb_n3.shape[0])
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    chunk = 16384
    if n <= chunk:
        return cv2.cvtColor(np.ascontiguousarray(rgb_n3, dtype=np.float32)[None, :, :], cv2.COLOR_RGB2Lab)[0]
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        out[i:j] = cv2.cvtColor(np.ascontiguousarray(rgb_n3[i:j], dtype=np.float32)[None, :, :], cv2.COLOR_RGB2Lab)[0]
    return out


def _smooth_lab_transfer_params(
    valid: list[bool],
    raw_params: list[tuple[float, float, float, float] | None],
) -> list[tuple[float, float, float, float] | None]:
    """Apply 3-to-5-frame temporal smoothing to CIE Lab transfer params (g_L, shift_L, da, db) with cut guard."""
    n = len(raw_params)
    if n < 3:
        return list(raw_params)
    weights = (0.10, 0.20, 0.40, 0.20, 0.10) if n >= 5 else (0.25, 0.50, 0.25)
    half = len(weights) // 2
    out: list[tuple[float, float, float, float] | None] = [None] * n

    for t in range(n):
        cur = raw_params[t]
        if not valid[t] or cur is None:
            continue
        g0, sh0, da0, db0 = cur
        w_sum = 0.0
        acc_g = 0.0
        acc_sh = 0.0
        acc_da = 0.0
        acc_db = 0.0
        for off in range(-half, half + 1):
            j = t + off
            if j < 0 or j >= n or (not valid[j]) or raw_params[j] is None:
                continue
            gj, shj, daj, dbj = raw_params[j]  # type: ignore[misc]
            # Cut guard: do not bleed color transfer parameters across abrupt lighting/scene jumps
            if abs(shj - sh0) > 15.0 or abs(daj - da0) > 12.0 or abs(dbj - db0) > 12.0 or abs(gj - g0) > 0.25:
                continue
            wj = weights[off + half]
            w_sum += wj
            acc_g += wj * gj
            acc_sh += wj * shj
            acc_da += wj * daj
            acc_db += wj * dbj
        if w_sum > 1e-6:
            inv_w = 1.0 / w_sum
            out[t] = (
                max(0.80, min(1.25, acc_g * inv_w)),
                acc_sh * inv_w,
                acc_da * inv_w,
                acc_db * inv_w,
            )
        else:
            out[t] = cur
    return out


def composite_stage2_frames(
    base_images: np.ndarray,
    stage2_images: np.ndarray,
    composite_mask: np.ndarray,
    *,
    color_match: bool = True,
    ring_radius_px: int = 16,
) -> np.ndarray:
    """Composite Stage-2 repaired frames onto base_images at 1x native resolution.

    - Operates strictly inside each frame's tight active mask ROI (zero full-batch clip/copy overhead).
    - Uses unblurred ring-masked CIE Lab median/MAD color transfer (L affine gain clamped [0.80, 1.25],
      a/b shift-only) with 3-to-5-frame temporal transfer-parameter smoothing and NaN finite guards.
    - Uses cv2.INTER_CUBIC when reconciling <= 16 px VAE spatial rounding mismatches.
    - When stage2_images has fewer frames than base_images, keeps the original base_images tail untouched.
    - Preserves background and occluder pixels (where composite_mask == 0) bit-identically untouched.
    """
    base_raw = np.asarray(base_images, dtype=np.float32)
    s2_raw = np.asarray(stage2_images, dtype=np.float32)
    if base_raw.ndim == 3:
        base_raw = base_raw[None, ...]
    if s2_raw.ndim == 3:
        s2_raw = s2_raw[None, ...]
    if base_raw.ndim != 4 or base_raw.shape[-1] < 3:
        raise ValueError(f"Expected base_images shape (B, H, W, 3), got {base_raw.shape}.")
    if s2_raw.ndim != 4 or s2_raw.shape[-1] < 3:
        raise ValueError(f"Expected stage2_images shape (B, H, W, 3), got {s2_raw.shape}.")

    b, h, w, _ = base_raw.shape
    b_s2, h_s2, w_s2, _ = s2_raw.shape

    if abs(h_s2 - h) > _MAX_VAE_SPATIAL_ROUND_PX or abs(w_s2 - w) > _MAX_VAE_SPATIAL_ROUND_PX:
        raise ValueError(
            f"stage2_images spatial shape ({h_s2}x{w_s2}) differs from base_images ({h}x{w}) "
            f"by more than {_MAX_VAE_SPATIAL_ROUND_PX} px VAE rounding tolerance."
        )

    m_src, m_len = _prepare_mask_source(composite_mask)

    # Single full-batch output allocation (avoids 3x full-batch float32 copies!)
    out = np.empty((b, h, w, 3), dtype=np.float32)
    for t in range(b):
        frame_b = base_raw[t, :, :, :3]
        if math.isfinite(float(frame_b.min())) and math.isfinite(float(frame_b.max())):
            np.clip(frame_b, np.float32(0.0), np.float32(1.0), out=out[t])
        else:
            out[t] = np.where(np.isfinite(frame_b), np.clip(frame_b, np.float32(0.0), np.float32(1.0)), np.float32(0.0))

    n_comp = min(b, b_s2)
    rad = max(2, int(ring_radius_px))
    pad = rad + 12
    needs_spatial_resize = (h_s2 != h) or (w_s2 != w)

    # Cache single-frame resized mask when m_len == 1
    cached_m0: np.ndarray | None = _get_mask_frame(m_src, m_len, 0, h, w) if m_len == 1 else None
    cached_bbox0: tuple[int, int, int, int] | None = None
    if cached_m0 is not None:
        ys0, xs0 = np.nonzero(cached_m0 > np.float32(1e-4))
        if ys0.size > 0:
            cached_bbox0 = (
                max(0, int(ys0.min()) - pad),
                min(h, int(ys0.max()) + 1 + pad),
                max(0, int(xs0.min()) - pad),
                min(w, int(xs0.max()) + 1 + pad),
            )

    def _fetch_s2_roi(t_idx: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        if not needs_spatial_resize:
            return s2_raw[t_idx, y0:y1, x0:x1, :3]
        s2_f = s2_raw[t_idx, :, :, :3]
        if not (math.isfinite(float(s2_f.min())) and math.isfinite(float(s2_f.max()))):
            fin_f = np.all(np.isfinite(s2_f), axis=-1)
            s2_clean = np.where(fin_f[..., None], np.clip(s2_f, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
            resized = cv2.resize(s2_clean, (w, h), interpolation=cv2.INTER_CUBIC)
            bad_rs = cv2.resize((~fin_f).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            resized[bad_rs] = np.nan
            return resized[y0:y1, x0:x1]
        resized = cv2.resize(s2_f, (w, h), interpolation=cv2.INTER_CUBIC)
        return resized[y0:y1, x0:x1]

    # Pass 1: Collect ROI bboxes and unblurred CIE Lab ring median/MAD transfer params for temporal smoothing
    bboxes: list[tuple[int, int, int, int] | None] = [None] * n_comp
    ring_valid: list[bool] = [False] * n_comp
    raw_params: list[tuple[float, float, float, float] | None] = [None] * n_comp

    for t in range(n_comp):
        if m_len == 1:
            m_t = cached_m0
            bb = cached_bbox0
        else:
            m_t = _get_mask_frame(m_src, m_len, t, h, w)
            if m_t is None:
                continue
            ys, xs = np.nonzero(m_t > np.float32(1e-4))
            if ys.size == 0:
                continue
            bb = (
                max(0, int(ys.min()) - pad),
                min(h, int(ys.max()) + 1 + pad),
                max(0, int(xs.min()) - pad),
                min(w, int(xs.max()) + 1 + pad),
            )
        if m_t is None or bb is None:
            continue
        bboxes[t] = bb
        if not color_match:
            continue

        y0, y1, x0, x1 = bb
        m_roi = m_t[y0:y1, x0:x1]
        active_u8 = np.where(m_roi > np.float32(0.05), np.uint8(255), np.uint8(0))
        if not bool(active_u8.any()):
            continue
        dilated = _dilate_active_fast(active_u8, rad)
        ring = (dilated > 0) & (m_roi < np.float32(0.05))
        if int(ring.sum()) < 32:
            continue

        base_roi = out[t, y0:y1, x0:x1]
        s2_roi_raw = _fetch_s2_roi(t, y0, y1, x0, x1)
        s2_fin = np.all(np.isfinite(s2_roi_raw), axis=-1)
        base_fin = np.all(np.isfinite(base_roi), axis=-1)
        ring = ring & s2_fin & base_fin
        if int(ring.sum()) < 32:
            continue

        b_px = np.clip(base_roi[ring], np.float32(0.0), np.float32(1.0))
        s_px = np.clip(s2_roi_raw[ring], np.float32(0.0), np.float32(1.0))
        b_lab = _rgb_pixels_to_lab(b_px)
        s_lab = _rgb_pixels_to_lab(s_px)

        if not (np.all(np.isfinite(b_lab)) and np.all(np.isfinite(s_lab))):
            continue

        b_med = np.median(b_lab, axis=0)
        s_med = np.median(s_lab, axis=0)
        b_mad_L = float(np.median(np.abs(b_lab[:, 0] - b_med[0])))
        s_mad_L = float(np.median(np.abs(s_lab[:, 0] - s_med[0])))

        if s_mad_L >= 0.8 and b_mad_L >= 0.8:
            g_L = float(np.clip(b_mad_L / max(s_mad_L, 1e-4), 0.80, 1.25))
        else:
            g_L = 1.0
        sh_L = float(b_med[0]) - g_L * float(s_med[0])
        da = float(b_med[1] - s_med[1])
        db = float(b_med[2] - s_med[2])

        if math.isfinite(g_L) and math.isfinite(sh_L) and math.isfinite(da) and math.isfinite(db):
            ring_valid[t] = True
            raw_params[t] = (g_L, sh_L, da, db)

    smooth_params = _smooth_lab_transfer_params(ring_valid, raw_params) if color_match else raw_params

    # Pass 2: Apply temporally smoothed CIE Lab color transfer & composite strictly inside ROI
    for t in range(n_comp):
        bb = bboxes[t]
        if bb is None:
            continue
        m_t = cached_m0 if m_len == 1 else _get_mask_frame(m_src, m_len, t, h, w)
        if m_t is None:
            continue
        y0, y1, x0, x1 = bb
        m_roi = m_t[y0:y1, x0:x1]
        base_roi = out[t, y0:y1, x0:x1]
        s2_roi_raw = _fetch_s2_roi(t, y0, y1, x0, x1)

        s2_fin = np.all(np.isfinite(s2_roi_raw), axis=-1)
        s2_roi_safe = np.where(
            s2_fin[..., None],
            np.clip(s2_roi_raw, np.float32(0.0), np.float32(1.0)),
            base_roi,
        ).astype(np.float32, copy=False)

        matched_roi = s2_roi_safe
        valid_s2 = s2_fin
        params_t = smooth_params[t] if color_match else None
        if params_t is not None:
            g_L, sh_L, da, db = params_t
            s2_lab = cv2.cvtColor(np.ascontiguousarray(s2_roi_safe, dtype=np.float32), cv2.COLOR_RGB2Lab)
            s2_lab[..., 0] = np.clip(s2_lab[..., 0] * np.float32(g_L) + np.float32(sh_L), np.float32(0.0), np.float32(100.0))
            s2_lab[..., 1] = np.clip(s2_lab[..., 1] + np.float32(da), np.float32(-127.0), np.float32(127.0))
            s2_lab[..., 2] = np.clip(s2_lab[..., 2] + np.float32(db), np.float32(-127.0), np.float32(127.0))
            matched_cand = cv2.cvtColor(s2_lab, cv2.COLOR_Lab2RGB)
            m_fin = np.all(np.isfinite(matched_cand), axis=-1)
            valid_s2 = s2_fin & m_fin
            matched_roi = np.where(
                valid_s2[..., None],
                np.clip(matched_cand, np.float32(0.0), np.float32(1.0)),
                base_roi,
            )

        m3 = m_roi[..., None]
        comp_roi = base_roi * (np.float32(1.0) - m3) + matched_roi * m3
        comp_fin = np.all(np.isfinite(comp_roi), axis=-1)[..., None]
        safe_comp = np.where(comp_fin, np.clip(comp_roi, np.float32(0.0), np.float32(1.0)), base_roi)
        out[t, y0:y1, x0:x1] = np.where((m3 > np.float32(0.0)) & valid_s2[..., None], safe_comp, base_roi)

    # Frames n_comp..b-1 remain exact original base[n_comp:] untouched!
    return out
