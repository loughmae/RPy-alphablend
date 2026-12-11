#!/usr/bin/env python3
"""
Image Series Comparison & Longitudinal QC Tool (v7.2 — White et al. 2025 Python Edition)
======================================================================================

Single-file Python application emulating the MATLAB image-quality-metric (IQM)
QC framework from:
    White OA, Shur J, Castagnoli F, et al.
    "Quantitative image quality metrics enable resource-efficient quality control
    of clinically applied AI-based reconstructions in MRI."
    Magnetic Resonance Materials in Physics, Biology and Medicine (2025) 38:547-560.
    https://doi.org/10.1007/s10334-025-01253-3

Key capabilities
----------------
1. White et al. (2025) parity & transparency:
   - Computes all 11 paired + 3 unpaired IQMs from the paper (BRISQUE optional),
     grouped by mathematical family with explicit provenance tags:
       * Paper-Match  : matches the paper / MATLAB formulation closely
       * Paper-Approx : same metric family, documented Python approximation
       * Extension    : local physics / sensitivity extensions beyond the paper
   - Automated Central 1/3 x 1/3 ROI mode (Fig. 2) + batch analysis across all
     matched slices of a series, alongside manual Signal/Noise ROI mode.
   - Natural-log transform ln(IQM) and fixed-baseline Shewhart control charts
     with Rules 1-4 (Table 3), per-exam box plots (Figs. 3-4), and Green/Amber/Red
     status (Fig. 6).
   - Percentage relative-difference map |I2 - I1| / max(I1) * 100% (Fig. 5),
     plus signed difference map and SSIM map.

2. Stage 1-2 multi-format & quantitative hardening:
   - Reads single-frame DICOM (applying Modality LUT / RescaleSlope & Intercept
     via pydicom), PNG, JPEG, BMP, and single-page 8/16-bit TIFF without silent
     8-bit truncation.
   - Separates unwindowed quantitative analysis arrays from display rendering
     (supports negative rescaled HU values and MONOCHROME1 polarity inversion).
   - Builds boolean validity masks excluding DICOM pixel padding (in stored
     pixel space before rescaling) and out-of-FOV registration borders.
   - Deterministic rigid registration (SimpleITK, fixed seed), explicit error
     propagation (no silent resize fallback), and aligned viewer display.
   - Strict ROI validation (no silent clipping), float64 squared differences,
     and fixed summary-row alignment.

Usage
-----
    Run GUI:
        python ImageSeriesComparisonTool_v7_White2025.py

    Run built-in verification tests (works headless, no GUI required):
        python ImageSeriesComparisonTool_v7_White2025.py --selftest

Dependencies
------------
    Required for GUI:
        pip install numpy scipy PyQt5 pyqtgraph pydicom scikit-image Pillow tifffile
    Optional:
        pip install SimpleITK                  # Rigid registration
        pip install brisque                    # No-reference BRISQUE metric
        pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg pyjpegls  # Compressed DICOM
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import re
import sys
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, sobel
from scipy.spatial.distance import braycurtis

# ── Optional & runtime-checked dependencies ──────────────────────────────────

try:
    import pydicom
    try:
        from pydicom.pixels import apply_modality_lut as _pydicom_apply_modality_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import (
            apply_modality_lut as _pydicom_apply_modality_lut,
        )
    HAVE_PYDICOM = True
except ImportError:
    pydicom = None  # type: ignore
    _pydicom_apply_modality_lut = None  # type: ignore
    HAVE_PYDICOM = False

try:
    from skimage.metrics import structural_similarity as _sk_ssim
    from skimage.transform import resize as _sk_resize
    HAVE_SKIMAGE = True
except ImportError:
    _sk_ssim = None  # type: ignore
    _sk_resize = None  # type: ignore
    HAVE_SKIMAGE = False

try:
    import SimpleITK as sitk
    HAVE_SITK = True
except ImportError:
    sitk = None  # type: ignore
    HAVE_SITK = False

try:
    from PIL import Image as PILImage
    HAVE_PIL = True
except ImportError:
    PILImage = None  # type: ignore
    HAVE_PIL = False

try:
    import tifffile
    HAVE_TIFFFILE = True
except ImportError:
    tifffile = None  # type: ignore
    HAVE_TIFFFILE = False

try:
    from brisque import BRISQUE as _BrisqueObj
    HAVE_BRISQUE = True
except ImportError:
    _BrisqueObj = None  # type: ignore
    HAVE_BRISQUE = False

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QFileDialog, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QSlider, QWidget, QMessageBox, QTableWidget,
        QTableWidgetItem, QHeaderView, QInputDialog, QCheckBox, QGroupBox,
        QComboBox, QRadioButton, QButtonGroup, QSpinBox, QDoubleSpinBox,
        QDialog, QTextEdit, QSplitter, QTabWidget, QListWidget,
        QListWidgetItem, QScrollArea, QFrame,
    )
    from PyQt5.QtCore import Qt, QEvent
    from PyQt5.QtGui import QColor, QFont
    HAVE_PYQT5 = True
except ImportError:
    HAVE_PYQT5 = False

try:
    import pyqtgraph as pg
    HAVE_PYQTGRAPH = True
except ImportError:
    pg = None  # type: ignore
    HAVE_PYQTGRAPH = False


# ═══════════════════════════════════════════════════════════════════════════════
#  Constants & Metric Catalog (Grouping, Provenance & Relationships)
# ═══════════════════════════════════════════════════════════════════════════════

TOOL_VERSION = "v7.2-White2025"
HIST_BINS = 256
F32 = np.float32
RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
TIFF_EXTENSIONS = {".tif", ".tiff"}
_BITS_TO_MAX = {8: 255.0, 10: 1023.0, 12: 4095.0, 14: 16383.0, 16: 65535.0}


@dataclass(frozen=True)
class MetricSpec:
    key: str
    group: str
    provenance: str          # "Paper-Match" | "Paper-Approx" | "Extension"
    paired: bool             # True = paired/full-reference, False = unpaired/ROI
    direction: str           # Interpretation guide
    log_eligible: bool       # Whether ln(x) is meaningful for Shewhart control chart
    relationship: str        # Explicit mathematical relationship to peer metrics


METRIC_CATALOG: Tuple[MetricSpec, ...] = (
    # ── Group 1: Pixelwise Error & Energy (Paired) ────────────────────────────
    MetricSpec(
        "MSE", "1. Pixelwise Error & Energy", "Paper-Match", True,
        "Lower = closer (0 identical)", True,
        "Baseline squared-error metric (float64); FN = sqrt(N*MSE), pSNR = 10*log10(peak^2/MSE).",
    ),
    MetricSpec(
        "pSNR_PaperMaxRef", "1. Pixelwise Error & Energy", "Paper-Match", True,
        "Higher = closer (dB)", True,
        "White et al. Table 2: 10*log10(max(Ref)^2 / MSE); monotonic transform of MSE using Ref peak.",
    ),
    MetricSpec(
        "pSNR_FixedRange", "1. Pixelwise Error & Energy", "Extension", True,
        "Higher = closer (dB)", True,
        "10*log10(R^2 / MSE) using locked user range R so slices share an invariant ruler.",
    ),
    MetricSpec(
        "FN", "1. Pixelwise Error & Energy", "Paper-Match", True,
        "Lower = closer (0 identical)", True,
        "Frobenius norm ||I2 - I1||_F = sqrt(N * MSE); confounded by pixel count N if ROI size changes.",
    ),
    MetricSpec(
        "MAD", "1. Pixelwise Error & Energy", "Extension", True,
        "Lower = closer (0 identical)", True,
        "Mean absolute difference mean(|I2 - I1|); less sensitive to single outliers than MSE.",
    ),
    MetricSpec(
        "P95_AD", "1. Pixelwise Error & Energy", "Extension", True,
        "Lower = closer", True,
        "95th percentile of |I2 - I1|; detects localised differences diluted by global MAD/MSE.",
    ),
    MetricSpec(
        "P99_AD", "1. Pixelwise Error & Energy", "Extension", True,
        "Lower = closer", True,
        "99th percentile of |I2 - I1|; captures focal artefacts without single-pixel MaxAD noise.",
    ),
    MetricSpec(
        "MaxAD", "1. Pixelwise Error & Energy", "Extension", True,
        "Lower = closer", True,
        "Maximum absolute pixel error max(|I2 - I1|); driven by worst single pixel.",
    ),
    MetricSpec(
        "RelDiff_MeanPct", "1. Pixelwise Error & Energy", "Paper-Match", True,
        "Lower = closer (%)", True,
        "White et al. Fig. 5: mean(|I2 - I1| / max(I1)) * 100%.",
    ),
    MetricSpec(
        "RelDiff_P99Pct", "1. Pixelwise Error & Energy", "Extension", True,
        "Lower = closer (%)", True,
        "99th percentile of |I2 - I1| / max(I1) * 100%; focal complement to Fig. 5 map.",
    ),
    MetricSpec(
        "MSE_8bitShared", "1. Pixelwise Error & Energy", "Extension", True,
        "Lower = closer (legacy v4)", True,
        "Legacy v4 continuity: MSE after shared per-pair min-max map to [0,255] (ruler varies per slice).",
    ),
    MetricSpec(
        "pSNR_8bitShared", "1. Pixelwise Error & Energy", "Extension", True,
        "Higher = closer (legacy v4)", True,
        "Legacy v4 continuity: 10*log10(255^2 / MSE_8bitShared); monotonic transform of MSE_8bitShared.",
    ),

    # ── Group 2: Structural & Perceptual Fidelity (Paired) ────────────────────
    MetricSpec(
        "SSIM", "2. Structural & Perceptual", "Paper-Match", True,
        "Higher = closer (1 identical)", True,
        "MATLAB-matched Gaussian SSIM (11x11, sigma=1.5, K1=0.01, K2=0.03) over locked range R.",
    ),
    MetricSpec(
        "SSIM_P05", "2. Structural & Perceptual", "Extension", True,
        "Higher = closer (1 identical)", True,
        "5th-percentile local SSIM; exposes regional (>5% area) degradations diluted by mean SSIM.",
    ),
    MetricSpec(
        "SSIM_P01", "2. Structural & Perceptual", "Extension", True,
        "Higher = closer (1 identical)", True,
        "1st-percentile local SSIM (worst 1% patches); catches focal 1-2% artefacts/hallucinations missed by P05 and mean SSIM.",
    ),
    MetricSpec(
        "VIF_Approx", "2. Structural & Perceptual", "Paper-Approx", True,
        "~1 identical (>1 if sharpened)", True,
        "4-scale spatial VIFP (Sheikh & Bovik) scaled to [0,255] via range R; approximation to wavelet VIF.",
    ),

    # ── Group 3: Vector & Intensity-Scale Similarity (Paired) ─────────────────
    MetricSpec(
        "SAM_rad", "3. Vector & Intensity Scaling", "Paper-Match", True,
        "Lower = closer (0 identical, rad)", True,
        "White et al. Table 2: arccos(I1.I2 / (||I1|| ||I2||)) in radians; blind to uniform gain scaling.",
    ),
    MetricSpec(
        "SAM_deg", "3. Vector & Intensity Scaling", "Extension", True,
        "Lower = closer (deg, legacy v4)", True,
        "Exact unit conversion: SAM_deg = SAM_rad * 180 / pi.",
    ),
    MetricSpec(
        "BCD", "3. Vector & Intensity Scaling", "Paper-Match", True,
        "Lower = closer (0 identical)", True,
        "Bray-Curtis sum|I1-I2|/sum|I1+I2|; valid for non-negative intensities only (NaN on signed HU).",
    ),
    MetricSpec(
        "MeanDiff", "3. Vector & Intensity Scaling", "Extension", True,
        "0 = no intensity bias", False,
        "Signed bias mean(I2) - mean(I1); separates global offset from structural mismatch.",
    ),
    MetricSpec(
        "LinSlope", "3. Vector & Intensity Scaling", "Extension", True,
        "1.0 = no gain scaling", True,
        "OLS fit slope m in I2 ~ m*I1 + c; detects pure multiplicative scaling missed by SAM.",
    ),
    MetricSpec(
        "LinIntercept", "3. Vector & Intensity Scaling", "Extension", True,
        "0.0 = no additive offset", False,
        "OLS fit intercept c in I2 ~ m*I1 + c.",
    ),
    MetricSpec(
        "Pearson_r", "3. Vector & Intensity Scaling", "Extension", True,
        "Higher = closer (1 linear match)", False,
        "Linear correlation r; invariant to both gain m and offset c, isolating nonlinear/noise differences.",
    ),

    # ── Group 4: Distribution / Histogram Overlap (Paired, Spatially Blind) ───
    MetricSpec(
        "BC", "4. Histogram Overlap (Spatially Blind)", "Paper-Match", True,
        "Higher = closer (1 identical)", True,
        "Bhattacharyya coefficient sum(sqrt(p*q)); spatially blind (identical for shuffled pixels).",
    ),
    MetricSpec(
        "BD", "4. Histogram Overlap (Spatially Blind)", "Paper-Match", True,
        "Lower = closer (0 identical)", True,
        "Exact transform: BD = -ln(BC). Spatially blind.",
    ),
    MetricSpec(
        "Chi2", "4. Histogram Overlap (Spatially Blind)", "Paper-Match", True,
        "Lower = closer (0 identical)", True,
        "Symmetric chi-square histogram distance 0.5*sum((p-q)^2/(p+q)); spatially blind.",
    ),
    MetricSpec(
        "WJS", "4. Histogram Overlap (Spatially Blind)", "Paper-Match", True,
        "Higher = closer (1 identical)", True,
        "Weighted Jaccard similarity sum(min(p,q))/sum(max(p,q)); spatially blind.",
    ),

    # ── Group 5: No-Reference / Single-Image Quality (Unpaired) ───────────────
    MetricSpec(
        "Entropy1", "5. No-Reference (Unpaired)", "Paper-Match", False,
        "Information content (bits, Ref)", True,
        "256-bin Shannon entropy of Reference; paper found low sensitivity to recon perturbations.",
    ),
    MetricSpec(
        "Entropy2", "5. No-Reference (Unpaired)", "Paper-Match", False,
        "Information content (bits, Test)", True,
        "256-bin Shannon entropy of Test image.",
    ),
    MetricSpec(
        "Tenengrad1", "5. No-Reference (Unpaired)", "Paper-Match", False,
        "Higher = sharper/noisier (Ref)", True,
        "Mean squared Sobel gradient on [0,1]-scaled Ref (matches MATLAB im2double scale in Fig. 4).",
    ),
    MetricSpec(
        "Tenengrad2", "5. No-Reference (Unpaired)", "Paper-Match", False,
        "Higher = sharper/noisier (Test)", True,
        "Mean squared Sobel gradient on [0,1]-scaled Test image.",
    ),
    MetricSpec(
        "Tenengrad_Ratio", "5. No-Reference (Unpaired)", "Extension", False,
        "1.0 = matched edge energy", True,
        "Tenengrad2 / Tenengrad1; >1 suggests sharpening or higher noise, <1 suggests smoothing.",
    ),
    MetricSpec(
        "BRISQUE1", "5. No-Reference (Unpaired)", "Paper-Approx", False,
        "Lower = more natural (Ref)", True,
        "Optional Python BRISQUE on Ref (SVR weights differ slightly from MATLAB brisque()).",
    ),
    MetricSpec(
        "BRISQUE2", "5. No-Reference (Unpaired)", "Paper-Approx", False,
        "Lower = more natural (Test)", True,
        "Optional Python BRISQUE on Test; in White et al., only unpaired metric triggering Rule 4 (RR3).",
    ),

    # ── Group 6: Local ROI Physics & Basic Statistics (Extensions) ────────────
    MetricSpec(
        "Mean1", "6. Local ROI & Basic Stats", "Extension", False,
        "Mean intensity (Ref)", False,
        "Mean intensity inside evaluated region of Series 1.",
    ),
    MetricSpec(
        "SD1", "6. Local ROI & Basic Stats", "Extension", False,
        "Intensity SD (Ref)", True,
        "Standard deviation inside evaluated region of Series 1.",
    ),
    MetricSpec(
        "Mean2", "6. Local ROI & Basic Stats", "Extension", False,
        "Mean intensity (Test)", False,
        "Mean intensity inside evaluated region of Series 2.",
    ),
    MetricSpec(
        "SD2", "6. Local ROI & Basic Stats", "Extension", False,
        "Intensity SD (Test)", True,
        "Standard deviation inside evaluated region of Series 2.",
    ),
    MetricSpec(
        "SNR1", "6. Local ROI & Basic Stats", "Extension", False,
        "Higher = cleaner (Ref bg-ROI)", True,
        "Background-ROI SNR = mean(Signal)/SD(Noise); caution with MRI parallel imaging & CT offsets.",
    ),
    MetricSpec(
        "SDNR1", "6. Local ROI & Basic Stats", "Extension", False,
        "Signed contrast/noise (Ref)", False,
        "(mean(Signal) - mean(Noise)) / SD(Noise); offset-invariant unlike SNR.",
    ),
    MetricSpec(
        "CNR1", "6. Local ROI & Basic Stats", "Extension", False,
        "Magnitude contrast/noise (Ref)", True,
        "abs(SDNR1).",
    ),
    MetricSpec(
        "SNR2", "6. Local ROI & Basic Stats", "Extension", False,
        "Higher = cleaner (Test bg-ROI)", True,
        "Background-ROI SNR on Series 2.",
    ),
    MetricSpec(
        "SDNR2", "6. Local ROI & Basic Stats", "Extension", False,
        "Signed contrast/noise (Test)", False,
        "Signed SDNR on Series 2.",
    ),
    MetricSpec(
        "CNR2", "6. Local ROI & Basic Stats", "Extension", False,
        "Magnitude contrast/noise (Test)", True,
        "abs(SDNR2).",
    ),
    MetricSpec(
        "SNR_PctDelta", "6. Local ROI & Basic Stats", "Extension", False,
        "% change vs Ref", False,
        "(SNR2 - SNR1) / |SNR1| * 100%.",
    ),
    MetricSpec(
        "SDNR_PctDelta", "6. Local ROI & Basic Stats", "Extension", False,
        "% change vs Ref", False,
        "(SDNR2 - SDNR1) / |SDNR1| * 100%.",
    ),
    MetricSpec(
        "CNR_PctDelta", "6. Local ROI & Basic Stats", "Extension", False,
        "% change vs Ref", False,
        "(CNR2 - CNR1) / |CNR1| * 100%.",
    ),
    MetricSpec(
        "NoiseSD_Ratio", "6. Local ROI & Basic Stats", "Extension", False,
        "1.0 = matched noise SD", True,
        "SD(Noise2) / SD(Noise1); isolates background noise change directly.",
    ),
)

METRIC_BY_KEY: Dict[str, MetricSpec] = {m.key: m for m in METRIC_CATALOG}
METRIC_KEYS: List[str] = [m.key for m in METRIC_CATALOG]

META_COLUMNS: List[str] = [
    "ExamID",
    "Series",
    "Slice",
    "ROI_Mode",
    "RegStatus",
    "ValidPixelsPct",
    "MethodTag",
]
COLUMNS: List[str] = META_COLUMNS + METRIC_KEYS + ["Errors"]
COL_INDEX: Dict[str, int] = {c: i for i, c in enumerate(COLUMNS)}
CHART_COLS: List[str] = list(METRIC_KEYS)


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Structures & Exceptions
# ═══════════════════════════════════════════════════════════════════════════════

class RegistrationError(RuntimeError):
    """Raised when rigid registration fails (never silently ignored)."""


class ImageFormatError(ValueError):
    """Raised for unsupported or ambiguous image files."""


class ROIValidationError(ValueError):
    """Raised when an ROI is rotated, empty, out of bounds, or too small."""


@dataclass
class LoadedImage:
    pixels: np.ndarray            # 2D float32, analysis domain (modality-rescaled for DICOM)
    valid_mask: np.ndarray        # 2D bool, True = valid pixel (excludes DICOM padding)
    filepath: str
    fmt: str                      # "DICOM" | "PNG" | "JPEG" | "TIFF" | "BMP"
    domain: str                   # "Quantitative-Modality" | "Quantitative-Stored" | "Display-Raster"
    bits_stored: int
    suggested_range: float
    modality: str = ""
    photometric: str = "MONOCHROME2"
    rescale_info: str = "none"
    units: str = ""
    transfer_syntax: str = ""
    pixel_spacing: Optional[Tuple[float, float]] = None
    padding_excluded_count: int = 0
    notes: List[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════════
#  Natural Sorting & File / Image Reading (Stage 1-2 Hardened)
# ═══════════════════════════════════════════════════════════════════════════════

def natural_sort_key(path: str) -> List[Any]:
    name = os.path.basename(path)
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _ensure_2d_grayscale(arr: np.ndarray, source_desc: str = "image") -> Tuple[np.ndarray, str]:
    """
    Convert an image array to 2D float32 explicitly.
    - 2D: preserved directly.
    - 3-channel RGB: standard Rec.601 luminance 0.299R + 0.587G + 0.114B.
    - 4-channel RGBA: allowed ONLY if alpha channel is fully opaque (no ambiguity).
    """
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return arr.astype(F32, copy=False), "grayscale"

    if arr.ndim == 3:
        if arr.shape[-1] == 3:
            rgb = arr.astype(np.float64)
            gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            return gray.astype(F32), "rgb->luma601"
        if arr.shape[-1] == 4:
            alpha = arr[..., 3]
            max_alpha = 255 if arr.dtype == np.uint8 else (65535 if arr.dtype == np.uint16 else 1.0)
            if np.all(alpha == max_alpha):
                rgb = arr[..., :3].astype(np.float64)
                gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
                return gray.astype(F32), "rgba(opaque)->luma601"
            raise ImageFormatError(
                f"{source_desc}: RGBA image contains transparency; flatten against a known "
                "background before quantitative comparison."
            )
        if arr.shape[0] == 3 and arr.shape[1] > 4 and arr.shape[2] > 4:
            rgb = arr.astype(np.float64)
            gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            return gray.astype(F32), "chw-rgb->luma601"

    raise ImageFormatError(
        f"{source_desc}: expected 2D monochrome or 3-channel RGB image, got shape {arr.shape}."
    )


def _read_raster_image(filepath: str) -> LoadedImage:
    ext = os.path.splitext(filepath)[1].lower()
    notes: List[str] = []

    if ext in TIFF_EXTENSIONS:
        if HAVE_TIFFFILE:
            with tifffile.TiffFile(filepath) as tif:
                if len(tif.pages) != 1:
                    raise ImageFormatError(
                        f"{os.path.basename(filepath)}: multipage TIFF ({len(tif.pages)} pages) "
                        "is not supported in single-frame mode."
                    )
                page = tif.pages[0]
                photometric_name = str(getattr(page, "photometric", ""))
                # Reject non-grayscale/RGB photometric policies (e.g. CMYK, YCbCr, Palette)
                allowed_photo = {"MINISBLACK", "MINISWHITE", "RGB", "0", "1", "2"}
                photo_short = photometric_name.split(".")[-1].upper()
                if photo_short and photo_short not in allowed_photo:
                    raise ImageFormatError(
                        f"{os.path.basename(filepath)}: unsupported TIFF photometric "
                        f"interpretation '{photo_short}'."
                    )
                raw = page.asarray()
            dtype = raw.dtype
            if dtype == np.uint16:
                bits = 16
                sugg_range = 65535.0
                domain = "Quantitative-Stored"
            elif dtype == np.uint8:
                bits = 8
                sugg_range = 255.0
                domain = "Display-Raster"
            elif np.issubdtype(dtype, np.floating):
                bits = 16
                finite = raw[np.isfinite(raw)]
                sugg_range = float(finite.max() - finite.min()) if finite.size else 1.0
                sugg_range = sugg_range if sugg_range > 0 else 1.0
                domain = "Quantitative-Stored"
            else:
                raise ImageFormatError(
                    f"{os.path.basename(filepath)}: unsupported TIFF dtype '{dtype}'."
                )
            arr2d, conv = _ensure_2d_grayscale(raw, os.path.basename(filepath))
            if conv != "grayscale":
                notes.append(conv)
            photometric = "MONOCHROME1" if photo_short == "MINISWHITE" else "MONOCHROME2"
            return LoadedImage(
                pixels=arr2d,
                valid_mask=np.isfinite(arr2d),
                filepath=filepath,
                fmt="TIFF",
                domain=domain,
                bits_stored=bits,
                suggested_range=sugg_range,
                photometric=photometric,
                rescale_info=f"tiff:{dtype}:{conv}",
                notes=notes,
            )
        elif HAVE_PIL:
            with PILImage.open(filepath) as img:
                n_frames = getattr(img, "n_frames", 1)
                if n_frames != 1:
                    raise ImageFormatError(
                        f"{os.path.basename(filepath)}: multipage TIFF ({n_frames} frames) unsupported."
                    )
                mode = img.mode
                if mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                    raw = np.array(img, dtype=np.uint16)
                    bits, sugg_range, domain = 16, 65535.0, "Quantitative-Stored"
                elif mode in ("L", "RGB", "RGBA"):
                    raw = np.array(img)
                    bits, sugg_range, domain = 8, 255.0, "Display-Raster"
                else:
                    raise ImageFormatError(
                        f"{os.path.basename(filepath)}: TIFF mode '{mode}' requires 'tifffile' "
                        "(pip install tifffile) to avoid silent bit-depth loss."
                    )
            arr2d, conv = _ensure_2d_grayscale(raw, os.path.basename(filepath))
            if conv != "grayscale":
                notes.append(conv)
            return LoadedImage(
                pixels=arr2d,
                valid_mask=np.isfinite(arr2d),
                filepath=filepath,
                fmt="TIFF",
                domain=domain,
                bits_stored=bits,
                suggested_range=sugg_range,
                rescale_info=f"pil-tiff:{mode}:{conv}",
                notes=notes,
            )
        else:
            raise ImageFormatError("Install 'tifffile' or 'Pillow' to read TIFF images.")

    # PNG / JPEG / BMP
    if not HAVE_PIL:
        raise ImageFormatError("Install 'Pillow' (pip install Pillow) to read PNG/JPEG/BMP images.")

    with PILImage.open(filepath) as img:
        mode = img.mode
        if mode == "P":
            # Expand palette cleanly, checking transparency
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
            mode = img.mode
        raw = np.array(img)

    if raw.dtype == np.uint16 or mode in ("I;16", "I;16B", "I;16L", "I;16N"):
        bits = 16
        sugg_range = 65535.0
        domain = "Quantitative-Stored"
    else:
        bits = 8
        sugg_range = 255.0
        domain = "Display-Raster"

    arr2d, conv = _ensure_2d_grayscale(raw, os.path.basename(filepath))
    if conv != "grayscale":
        notes.append(conv)

    fmt_map = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".bmp": "BMP"}
    return LoadedImage(
        pixels=arr2d,
        valid_mask=np.isfinite(arr2d),
        filepath=filepath,
        fmt=fmt_map.get(ext, ext.lstrip(".").upper()),
        domain=domain,
        bits_stored=bits,
        suggested_range=sugg_range,
        rescale_info=f"raster:{mode}:{conv}",
        notes=notes,
    )


def _read_dicom_image(filepath: str, apply_modality: bool = True) -> LoadedImage:
    if not HAVE_PYDICOM:
        raise ImageFormatError("Install 'pydicom' (pip install pydicom) to read DICOM images.")

    ds = pydicom.dcmread(filepath)
    fname = os.path.basename(filepath)

    try:
        n_frames = int(getattr(ds, "NumberOfFrames", 1))
        if n_frames != 1:
            raise ImageFormatError(
                f"{fname}: multiframe DICOM ({n_frames} frames) is not yet supported."
            )

        if hasattr(ds, "SharedFunctionalGroupsSequence") or hasattr(
            ds, "PerFrameFunctionalGroupsSequence"
        ):
            raise ImageFormatError(
                f"{fname}: Enhanced DICOM functional groups require frame-level scaling "
                "(scheduled for Stage 5)."
            )

        photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper().strip()
        if photometric not in ("MONOCHROME1", "MONOCHROME2"):
            raise ImageFormatError(
                f"{fname}: colour DICOM ('{photometric}') is rejected to avoid unintended "
                "channel averaging."
            )

        ts_uid = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", "Unknown"))
        modality = str(getattr(ds, "Modality", "")).upper().strip()
        bits = int(getattr(ds, "BitsStored", 12))

        has_lut = bool(getattr(ds, "ModalityLUTSequence", None))
        has_slope = hasattr(ds, "RescaleSlope")
        has_intercept = hasattr(ds, "RescaleIntercept")
        if apply_modality and not has_lut and (has_slope != has_intercept):
            raise ImageFormatError(
                f"{fname}: incomplete linear rescale metadata (RescaleSlope and "
                "RescaleIntercept must both be present)."
            )

        # Decode stored pixel array (catches missing compressed-DICOM decoders clearly)
        try:
            stored = ds.pixel_array
        except Exception as exc:
            raise ImageFormatError(
                f"{fname}: failed to decode DICOM pixels (TransferSyntax={ts_uid}): {exc}\n"
                "Hint: for compressed DICOM install: "
                "pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg pyjpegls"
            ) from exc

        if stored.ndim != 2:
            stored = np.squeeze(stored)
            if stored.ndim != 2:
                raise ImageFormatError(f"{fname}: expected 2D monochrome DICOM, got {stored.shape}.")

        # Stage 2: Build pixel-padding validity mask in STORED domain BEFORE rescaling
        valid_mask = np.ones(stored.shape, dtype=bool)
        pad_excluded = 0
        if hasattr(ds, "PixelPaddingValue"):
            pad_val = int(ds.PixelPaddingValue)
            if hasattr(ds, "PixelPaddingRangeLimit"):
                pad_lim = int(ds.PixelPaddingRangeLimit)
                lo_p, hi_p = min(pad_val, pad_lim), max(pad_val, pad_lim)
                pad_mask = (stored >= lo_p) & (stored <= hi_p)
            else:
                pad_mask = stored == pad_val
            pad_excluded = int(np.count_nonzero(pad_mask))
            if pad_excluded < stored.size:  # guard against malformed all-padding header
                valid_mask &= ~pad_mask

        # Modality transformation
        units = str(getattr(ds, "RescaleType", "")).strip()
        if apply_modality and (has_lut or (has_slope and has_intercept)):
            rescaled = _pydicom_apply_modality_lut(stored, ds)
            arr2d = np.asarray(rescaled, dtype=F32)
            if has_lut:
                rescale_info = "ModalityLUT"
            else:
                slope = float(ds.RescaleSlope)
                intercept = float(ds.RescaleIntercept)
                rescale_info = f"slope={slope:g},intercept={intercept:g}"
            domain = "Quantitative-Modality"
            if not units and modality == "CT":
                units = "HU"
        else:
            arr2d = np.asarray(stored, dtype=F32)
            rescale_info = "stored(no-rescale)"
            domain = "Quantitative-Stored"

        valid_mask &= np.isfinite(arr2d)

        # Suggested comparison range R (invariant bit-depth/rescaled span)
        stored_span = float(_BITS_TO_MAX.get(bits, (1 << bits) - 1))
        if domain == "Quantitative-Modality" and not has_lut and has_slope:
            sugg_range = abs(float(ds.RescaleSlope)) * stored_span
            if sugg_range <= 0:
                sugg_range = stored_span
        else:
            sugg_range = stored_span

        px_spacing = None
        if hasattr(ds, "PixelSpacing") and len(ds.PixelSpacing) >= 2:
            try:
                px_spacing = (float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1]))
            except Exception:
                px_spacing = None

        notes = []
        if pad_excluded > 0:
            notes.append(f"excluded {pad_excluded} DICOM padding px")
        if photometric == "MONOCHROME1":
            notes.append("MONOCHROME1 display inverted")

        return LoadedImage(
            pixels=arr2d,
            valid_mask=valid_mask,
            filepath=filepath,
            fmt="DICOM",
            domain=domain,
            bits_stored=bits,
            suggested_range=sugg_range,
            modality=modality,
            photometric=photometric,
            rescale_info=rescale_info,
            units=units,
            transfer_syntax=ts_uid,
            pixel_spacing=px_spacing,
            padding_excluded_count=pad_excluded,
            notes=notes,
        )
    finally:
        del ds
        gc.collect()


def read_image(filepath: str, apply_modality: bool = True) -> LoadedImage:
    """Format-aware single-frame image reader supporting DICOM + PNG/JPEG/BMP/TIFF."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in RASTER_EXTENSIONS:
        return _read_raster_image(filepath)
    return _read_dicom_image(filepath, apply_modality=apply_modality)


# ═══════════════════════════════════════════════════════════════════════════════
#  Resampling & Deterministic Rigid Registration (with Valid-Overlap Masking)
# ═══════════════════════════════════════════════════════════════════════════════

def resample_to_match(
    source: np.ndarray,
    target_shape: Tuple[int, int],
    source_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize 2D array (and optional boolean valid mask) to target_shape."""
    src = np.asarray(source, dtype=F32)
    mask = np.ones(src.shape, dtype=bool) if source_mask is None else np.asarray(source_mask, dtype=bool)
    if src.shape == target_shape:
        return src, mask

    if HAVE_SKIMAGE:
        out = _sk_resize(
            src, target_shape, order=1, mode="reflect",
            anti_aliasing=True, preserve_range=True,
        ).astype(F32)
        mask_rs = _sk_resize(
            mask.astype(F32), target_shape, order=0, mode="constant",
            cval=0.0, anti_aliasing=False, preserve_range=True,
        ) >= 0.5
    else:
        from scipy.ndimage import zoom
        zy = target_shape[0] / float(src.shape[0])
        zx = target_shape[1] / float(src.shape[1])
        out = zoom(src, (zy, zx), order=1).astype(F32)
        mask_rs = zoom(mask.astype(F32), (zy, zx), order=0) >= 0.5
        # Guard rounding to exact shape
        out = out[: target_shape[0], : target_shape[1]]
        mask_rs = mask_rs[: target_shape[0], : target_shape[1]]

    return out, mask_rs & np.isfinite(out)


def register_rigid(
    fixed: np.ndarray,
    moving: np.ndarray,
    moving_mask: Optional[np.ndarray] = None,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Deterministic 2D rigid (Euler2D) registration via SimpleITK.

    Stage 1-2 improvements over v4:
      - Fixed random seed for reproducibility.
      - No silent fallback to resize on failure (raises RegistrationError).
      - Resamples validity mask so rotated/shifted out-of-FOV borders are excluded.
      - Returns explicit optimizer stop condition.
    """
    if not HAVE_SITK:
        raise RegistrationError(
            "SimpleITK is not installed. Install it with: pip install SimpleITK"
        )

    fixed_2d = np.squeeze(np.asarray(fixed, dtype=np.float64))
    if fixed_2d.ndim != 2:
        raise RegistrationError(f"Expected 2D fixed image, got shape {fixed_2d.shape}.")

    moving_rs, mask_rs = resample_to_match(moving, fixed_2d.shape, moving_mask)
    moving_2d = np.asarray(moving_rs, dtype=np.float64)

    fixed_sitk = sitk.GetImageFromArray(fixed_2d)
    moving_sitk = sitk.GetImageFromArray(moving_2d)
    mask_sitk = sitk.GetImageFromArray(mask_rs.astype(np.float32))

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.10, seed=int(random_seed))
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=100,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    tx_init = sitk.CenteredTransformInitializer(
        fixed_sitk,
        moving_sitk,
        sitk.Euler2DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    reg.SetInitialTransform(tx_init, inPlace=False)

    try:
        final_tx = reg.Execute(fixed_sitk, moving_sitk)
        stop_desc = reg.GetOptimizerStopConditionDescription().strip()
        iters = reg.GetOptimizerIteration()
        rs_img = sitk.Resample(
            moving_sitk, fixed_sitk, final_tx,
            sitk.sitkLinear, 0.0, moving_sitk.GetPixelID(),
        )
        # Resample mask with 0.0 outside FOV; require >= 0.999 so partial-border blend is excluded
        rs_mask = sitk.Resample(
            mask_sitk, fixed_sitk, final_tx,
            sitk.sitkLinear, 0.0, sitk.sitkFloat32,
        )
        aligned = sitk.GetArrayFromImage(rs_img).astype(F32)
        aligned_mask = (sitk.GetArrayFromImage(rs_mask) >= 0.999) & np.isfinite(aligned)
        status = f"RigidOK(iter={iters}; {stop_desc[:60]})"
        return aligned, aligned_mask, status
    except Exception as exc:
        raise RegistrationError(f"SimpleITK rigid registration failed: {exc}") from exc
    finally:
        del fixed_2d, moving_2d, fixed_sitk, moving_sitk, mask_sitk
        gc.collect()


# ═══════════════════════════════════════════════════════════════════════════════
#  ROI Extraction & Validation (Strict Bounds, Central 1/3 ROI for White et al.)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_central_third_bbox(shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """
    White et al. (2025) Fig. 2 central 1/3 x 1/3 ROI bounding box.
    For 640x640 -> 214x214 centred in the image (returns y0, y1, x0, x1).
    """
    h, w = int(shape[0]), int(shape[1])
    rh = max(3, int(round(h / 3.0)))
    rw = max(3, int(round(w / 3.0)))
    # Match paper's 214 for 640 (ceil(640/3) = 214)
    if h == 640:
        rh = 214
    if w == 640:
        rw = 214
    y0 = max(0, (h - rh) // 2)
    x0 = max(0, (w - rw) // 2)
    y1 = min(h, y0 + rh)
    x1 = min(w, x0 + rw)
    if (y1 - y0) < 3 or (x1 - x0) < 3:
        raise ROIValidationError(f"Image too small ({shape}) for central 1/3 ROI.")
    return y0, y1, x0, x1


def validate_rect_roi_bounds(
    pos_xy: Tuple[float, float],
    size_wh: Tuple[float, float],
    shape_hw: Tuple[int, int],
    angle_deg: float = 0.0,
    min_dim: int = 1,
    roi_name: str = "ROI",
) -> Tuple[int, int, int, int]:
    """
    Strict ROI validation (no silent clipping).
    Uses deterministic floor(origin) / ceil(far-edge) integer bounds.
    Returns (y0, y1, x0, x1).
    """
    if abs(float(angle_deg)) > 1e-3:
        raise ROIValidationError(
            f"{roi_name} is rotated ({angle_deg:.1f} deg). Reset rotation to 0 deg before analysis."
        )
    x, y = float(pos_xy[0]), float(pos_xy[1])
    w, h = float(size_wh[0]), float(size_wh[1])
    if w <= 0 or h <= 0:
        raise ROIValidationError(f"{roi_name} has non-positive size ({w:.1f} x {h:.1f}).")

    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = int(math.ceil(x + w))
    y1 = int(math.ceil(y + h))

    img_h, img_w = int(shape_hw[0]), int(shape_hw[1])
    if x0 < 0 or y0 < 0 or x1 > img_w or y1 > img_h:
        raise ROIValidationError(
            f"{roi_name} [{x0}:{x1}, {y0}:{y1}] extends outside image bounds "
            f"(0..{img_w}, 0..{img_h}). Move it fully inside the image."
        )
    if (x1 - x0) < min_dim or (y1 - y0) < min_dim:
        raise ROIValidationError(
            f"{roi_name} patch ({y1 - y0} x {x1 - x0}) is smaller than minimum "
            f"{min_dim} x {min_dim}."
        )
    return y0, y1, x0, x1


# ═══════════════════════════════════════════════════════════════════════════════
#  Core Metric Implementations (float64, Mask-Aware, MATLAB-Matched)
# ═══════════════════════════════════════════════════════════════════════════════

def _masked_1d(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.asarray(arr[mask], dtype=np.float64)


def metric_mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(diff * diff))


def metric_psnr_from_range(mse: float, peak_or_range: float) -> float:
    peak = float(peak_or_range)
    if not np.isfinite(peak) or peak <= 0.0:
        return float("nan")
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((peak * peak) / mse))


def metric_frobenius(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(diff.ravel()))


def metric_sam_rad(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    cosang = float(np.dot(af, bf)) / (na * nb)
    return float(np.arccos(np.clip(cosang, -1.0, 1.0)))


def metric_bray_curtis_safe(a: np.ndarray, b: np.ndarray) -> Tuple[float, Optional[str]]:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if np.min(af) < 0.0 or np.min(bf) < 0.0:
        return float("nan"), "Non-negative intensities required for Bray-Curtis"
    denom = float(np.sum(np.abs(af + bf)))
    if denom == 0.0:
        return float("nan"), "Zero denominator in Bray-Curtis"
    return float(braycurtis(af, bf)), None


def _to_shared_8bit(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    gmin = min(float(np.min(a64)), float(np.min(b64)))
    gmax = max(float(np.max(a64)), float(np.max(b64)))
    if gmax <= gmin:
        return np.zeros_like(a64), np.zeros_like(b64)
    scale = 255.0 / (gmax - gmin)
    return (a64 - gmin) * scale, (b64 - gmin) * scale


def metric_linear_relation(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (MeanDiff, LinSlope, LinIntercept, Pearson_r) for b ~ m*a + c."""
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    ma = float(np.mean(af))
    mb = float(np.mean(bf))
    mean_diff = mb - ma
    da = af - ma
    db = bf - mb
    va = float(np.dot(da, da))
    vb = float(np.dot(db, db))
    if va <= 0.0:
        return mean_diff, float("nan"), float("nan"), float("nan")
    cov = float(np.dot(da, db))
    slope = cov / va
    intercept = mb - slope * ma
    r = cov / math.sqrt(va * vb) if vb > 0.0 else float("nan")
    return mean_diff, slope, intercept, float(np.clip(r, -1.0, 1.0)) if np.isfinite(r) else float("nan")


def metric_histogram_overlap(
    a: np.ndarray,
    b: np.ndarray,
    fixed_bounds: Optional[Tuple[float, float]] = None,
    bins: int = HIST_BINS,
) -> Dict[str, float]:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if fixed_bounds is not None and fixed_bounds[1] > fixed_bounds[0]:
        lo, hi = float(fixed_bounds[0]), float(fixed_bounds[1])
    else:
        lo = min(float(np.min(af)), float(np.min(bf)))
        hi = max(float(np.max(af)), float(np.max(bf)))
        if hi <= lo:
            hi = lo + 1.0

    h1, _ = np.histogram(af, bins=bins, range=(lo, hi))
    h2, _ = np.histogram(bf, bins=bins, range=(lo, hi))
    s1 = float(h1.sum())
    s2 = float(h2.sum())
    if s1 == 0.0 or s2 == 0.0:
        return {"BC": float("nan"), "BD": float("nan"), "Chi2": float("nan"), "WJS": float("nan")}

    p = h1.astype(np.float64) / s1
    q = h2.astype(np.float64) / s2
    eps = 1e-15

    # Exact BC in [0, 1]; identical histograms -> BC=1.0, BD=0.0 (fixes v4's 1-eps bug)
    bc_raw = float(np.sum(np.sqrt(p * q)))
    bc = float(np.clip(bc_raw, 0.0, 1.0))
    bd = 0.0 if bc >= 1.0 else float(-np.log(max(bc, eps)))
    den = p + q
    ratio = np.divide((p - q) ** 2, den, out=np.zeros_like(den), where=den > eps)
    chi2 = float(0.5 * np.sum(ratio))
    max_sum = float(np.sum(np.maximum(p, q)))
    wjs = float(np.sum(np.minimum(p, q)) / max_sum) if max_sum > eps else float("nan")
    return {"BC": bc, "BD": bd, "Chi2": chi2, "WJS": wjs}


def metric_ssim_matlab_matched(
    a2d: np.ndarray,
    b2d: np.ndarray,
    data_range: float,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, np.ndarray]:
    """
    MATLAB-matched Gaussian-weighted SSIM (sigma=1.5, 11x11 window, K1=0.01, K2=0.03).
    Returns (mean_ssim, p05_ssim, p01_ssim, full_ssim_map_float32).

    Mask handling:
      - Masked pixels are filled with valid mean prior to Gaussian convolution to
        avoid NaN bleed, then mean and 5th-percentile SSIM are aggregated strictly
        over interior valid windows (eroded mask) where possible.
    """
    a64 = np.asarray(a2d, dtype=np.float64)
    b64 = np.asarray(b2d, dtype=np.float64)
    dr = float(data_range)
    if not np.isfinite(dr) or dr <= 0.0:
        raise ValueError("SSIM data_range must be positive and finite.")
    min_dim = min(a64.shape)
    if min_dim < 3:
        raise ValueError(f"Image/ROI too small for SSIM: {a64.shape}.")

    if valid_mask is None:
        mask = np.ones(a64.shape, dtype=bool)
    else:
        mask = np.asarray(valid_mask, dtype=bool)

    if not np.all(mask):
        if not np.any(mask):
            raise ValueError("No valid pixels available for SSIM.")
        a_work = a64.copy()
        b_work = b64.copy()
        a_work[~mask] = float(np.mean(a64[mask]))
        b_work[~mask] = float(np.mean(b64[mask]))
    else:
        a_work, b_work = a64, b64

    use_gauss = min_dim >= 11
    if HAVE_SKIMAGE:
        if use_gauss:
            _, ssim_map = _sk_ssim(
                a_work, b_work,
                data_range=dr,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                K1=0.01,
                K2=0.03,
                full=True,
            )
            pad = 5
        else:
            win = min_dim if (min_dim % 2 == 1) else (min_dim - 1)
            win = max(3, win)
            _, ssim_map = _sk_ssim(
                a_work, b_work,
                data_range=dr,
                win_size=win,
                K1=0.01,
                K2=0.03,
                full=True,
            )
            pad = win // 2
    else:
        # Pure-SciPy exact Gaussian-weighted SSIM matching MATLAB fspecial('gaussian', 11, 1.5)
        sigma = 1.5 if use_gauss else max(0.5, min_dim / 6.0)
        truncate = 3.5 if use_gauss else 2.0
        pad = int(truncate * sigma + 0.5)
        c1 = (0.01 * dr) ** 2
        c2 = (0.03 * dr) ** 2
        ux = gaussian_filter(a_work, sigma=sigma, truncate=truncate, mode="reflect")
        uy = gaussian_filter(b_work, sigma=sigma, truncate=truncate, mode="reflect")
        uxx = gaussian_filter(a_work * a_work, sigma=sigma, truncate=truncate, mode="reflect")
        uyy = gaussian_filter(b_work * b_work, sigma=sigma, truncate=truncate, mode="reflect")
        uxy = gaussian_filter(a_work * b_work, sigma=sigma, truncate=truncate, mode="reflect")
        vx = np.maximum(uxx - ux * ux, 0.0)
        vy = np.maximum(uyy - uy * uy, 0.0)
        vxy = uxy - ux * uy
        num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
        den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
        ssim_map = num / den

    # Aggregate over valid interior region (matching skimage crop=pad behaviour)
    eval_mask = mask.copy()
    if eval_mask.shape[0] > 2 * pad and eval_mask.shape[1] > 2 * pad:
        if not np.all(mask):
            struct = np.ones((2 * pad + 1, 2 * pad + 1), dtype=bool)
            eroded = binary_erosion(mask, structure=struct)
            if np.count_nonzero(eroded) >= 9:
                eval_mask = eroded
        else:
            eval_mask = np.zeros_like(mask, dtype=bool)
            eval_mask[pad:-pad, pad:-pad] = True

    vals = ssim_map[eval_mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("SSIM produced no finite pixels in valid region.")

    mean_ssim = float(np.mean(vals))
    p05_ssim = float(np.percentile(vals, 5.0))
    p01_ssim = float(np.percentile(vals, 1.0))
    return mean_ssim, p05_ssim, p01_ssim, ssim_map.astype(F32)


def metric_vifp_multiscale(
    a2d: np.ndarray,
    b2d: np.ndarray,
    data_range: float,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """
    4-scale spatial-domain Visual Information Fidelity (VIFP, Sheikh & Bovik 2006).
    Inputs are linearly mapped by 255 / data_range so sigma_nsq = 2.0 operates at
    consistent perceptual scale across 8-bit, 12-bit, 16-bit, and rescaled CT/MR data.
    Tagged Paper-Approx because exact MATLAB wavelet VIF can differ slightly.
    """
    dr = float(data_range)
    if not np.isfinite(dr) or dr <= 0.0:
        return float("nan")

    ref = np.asarray(a2d, dtype=np.float64)
    dist = np.asarray(b2d, dtype=np.float64)
    if valid_mask is not None and not np.all(valid_mask):
        mask = np.asarray(valid_mask, dtype=bool)
        if not np.any(mask):
            return float("nan")
        ref = ref.copy()
        dist = dist.copy()
        ref[~mask] = float(np.mean(ref[mask]))
        dist[~mask] = float(np.mean(dist[mask]))

    # Scale to 0..255 dynamic span (translation invariant)
    scale_factor = 255.0 / dr
    ref = ref * scale_factor
    dist = dist * scale_factor

    sigma_nsq = 2.0
    eps = 1e-10
    num = 0.0
    den = 0.0

    for scale in range(1, 5):
        n_win = 2 ** (4 - scale + 1) + 1  # 17, 9, 5, 3
        sd = n_win / 5.0
        if min(ref.shape) < max(6, n_win):
            if scale == 1:
                sd = max(0.6, min(ref.shape) / 5.0)
            else:
                break

        if scale > 1:
            ref = gaussian_filter(ref, sigma=sd, mode="reflect")[::2, ::2]
            dist = gaussian_filter(dist, sigma=sd, mode="reflect")[::2, ::2]

        mu1 = gaussian_filter(ref, sigma=sd, mode="reflect")
        mu2 = gaussian_filter(dist, sigma=sd, mode="reflect")
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = np.maximum(gaussian_filter(ref * ref, sigma=sd, mode="reflect") - mu1_sq, 0.0)
        sigma2_sq = np.maximum(gaussian_filter(dist * dist, sigma=sd, mode="reflect") - mu2_sq, 0.0)
        sigma12 = gaussian_filter(ref * dist, sigma=sd, mode="reflect") - mu1_mu2

        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12

        g = np.where(sigma1_sq < eps, 0.0, g)
        sv_sq = np.where(sigma1_sq < eps, sigma2_sq, sv_sq)
        sigma1_sq = np.where(sigma1_sq < eps, 0.0, sigma1_sq)

        g = np.where(sigma2_sq < eps, 0.0, g)
        sv_sq = np.where(sigma2_sq < eps, 0.0, sv_sq)

        sv_sq = np.where(g < 0.0, sigma2_sq, sv_sq)
        g = np.where(g < 0.0, 0.0, g)
        sv_sq = np.where(sv_sq <= eps, eps, sv_sq)

        num += float(np.sum(np.log10(1.0 + (g * g * sigma1_sq) / (sv_sq + sigma_nsq))))
        den += float(np.sum(np.log10(1.0 + sigma1_sq / sigma_nsq)))

    return float(num / den) if den > eps else float("nan")


def metric_entropy(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    vals = np.asarray(arr if mask is None else arr[mask], dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi <= lo:
        return 0.0
    hist, _ = np.histogram(vals, bins=HIST_BINS, range=(lo, hi))
    total = float(hist.sum())
    if total == 0.0:
        return 0.0
    pk = hist.astype(np.float64) / total
    pk = pk[pk > 0.0]
    return float(-np.sum(pk * np.log2(pk)))


def metric_tenengrad_norm01(
    arr2d: np.ndarray,
    data_range: float,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    White et al. Table 2 & Fig. 4 Tenengrad:
    (1/N) * sum(Gx^2 + Gy^2) after scaling intensity by 1 / data_range (MATLAB im2double scale).
    """
    dr = float(data_range)
    if not np.isfinite(dr) or dr <= 0.0:
        return float("nan")
    a64 = np.asarray(arr2d, dtype=np.float64) / dr
    if mask is not None and not np.all(mask):
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return float("nan")
        a_work = a64.copy()
        a_work[~m] = float(np.mean(a64[m]))
        gx = sobel(a_work, axis=1)
        gy = sobel(a_work, axis=0)
        eroded = binary_erosion(m)
        eval_m = eroded if np.any(eroded) else m
        return float(np.mean(gx[eval_m] ** 2 + gy[eval_m] ** 2))

    gx = sobel(a64, axis=1)
    gy = sobel(a64, axis=0)
    return float(np.mean(gx * gx + gy * gy))


def metric_brisque_optional(arr2d: np.ndarray) -> Tuple[float, Optional[str]]:
    if not HAVE_BRISQUE:
        return float("nan"), None
    try:
        a64 = np.asarray(arr2d, dtype=np.float64)
        lo, hi = float(np.nanmin(a64)), float(np.nanmax(a64))
        if hi <= lo:
            return float("nan"), "Constant image for BRISQUE"
        img8 = np.clip((a64 - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        rgb = np.stack([img8, img8, img8], axis=-1)
        score = float(_BrisqueObj(url=False).score(rgb))
        return score, None
    except Exception as exc:
        return float("nan"), f"BRISQUE failed: {exc}"


def compute_roi_metrics(signal_vals: np.ndarray, noise_vals: np.ndarray) -> Dict[str, float]:
    sig = np.asarray(signal_vals, dtype=np.float64)
    noi = np.asarray(noise_vals, dtype=np.float64)
    sig = sig[np.isfinite(sig)]
    noi = noi[np.isfinite(noi)]
    if sig.size == 0 or noi.size == 0:
        return {
            "mean_sig": float("nan"), "std_sig": float("nan"),
            "mean_noi": float("nan"), "std_noi": float("nan"),
            "SNR": float("nan"), "SDNR": float("nan"), "CNR": float("nan"),
        }
    mean_sig = float(np.mean(sig))
    std_sig = float(np.std(sig))
    mean_noi = float(np.mean(noi))
    std_noi = float(np.std(noi))
    if std_noi == 0.0:
        snr = sdnr = cnr = float("nan")
    else:
        snr = mean_sig / std_noi
        sdnr = (mean_sig - mean_noi) / std_noi
        cnr = abs(mean_sig - mean_noi) / std_noi
    return {
        "mean_sig": mean_sig, "std_sig": std_sig,
        "mean_noi": mean_noi, "std_noi": std_noi,
        "SNR": snr, "SDNR": sdnr, "CNR": cnr,
    }


def _pct_change(current: float, reference: float) -> float:
    try:
        ref = float(reference)
        cur = float(current)
    except (TypeError, ValueError):
        return float("nan")
    if ref == 0.0 or not np.isfinite(ref) or not np.isfinite(cur):
        return float("nan")
    return (cur - ref) / abs(ref) * 100.0


def compute_all_metrics(
    arr1: np.ndarray,
    arr2: np.ndarray,
    data_range: float,
    valid_mask: Optional[np.ndarray] = None,
    hist_fixed_bounds: Optional[Tuple[float, float]] = None,
    roi1: Optional[Dict[str, float]] = None,
    roi2: Optional[Dict[str, float]] = None,
    method_tag: str = "",
) -> Dict[str, Any]:
    """
    Compute all grouped paired, unpaired, and ROI metrics over valid overlap pixels.
    Returns dict containing every key in METRIC_KEYS plus internal maps & error log.
    """
    a2d = np.squeeze(np.asarray(arr1, dtype=F32))
    b2d = np.squeeze(np.asarray(arr2, dtype=F32))
    if a2d.ndim != 2 or b2d.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {a2d.shape} and {b2d.shape}.")
    if a2d.shape != b2d.shape:
        raise ValueError(f"Shape mismatch: {a2d.shape} vs {b2d.shape}.")

    dr = float(data_range)
    if not np.isfinite(dr) or dr <= 0.0:
        raise ValueError(f"Comparison range must be positive and finite, got {data_range}.")

    if valid_mask is None:
        mask = np.isfinite(a2d) & np.isfinite(b2d)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(a2d) & np.isfinite(b2d)

    valid_count = int(np.count_nonzero(mask))
    if valid_count == 0:
        raise ValueError("Valid overlap mask contains zero pixels.")
    valid_pct = 100.0 * valid_count / float(mask.size)

    a_v = _masked_1d(a2d, mask)
    b_v = _masked_1d(b2d, mask)
    abs_diff = np.abs(b_v - a_v)

    errors: Dict[str, str] = {}

    # ── Group 1: Pixelwise Error & Energy ─────────────────────────────────────
    mse_val = metric_mse(a_v, b_v)
    ref_max = float(np.max(a_v))
    psnr_paper = metric_psnr_from_range(mse_val, ref_max)
    if ref_max <= 0.0:
        errors["pSNR_PaperMaxRef"] = "max(Ref) <= 0"
    psnr_fixed = metric_psnr_from_range(mse_val, dr)
    fn_val = metric_frobenius(a_v, b_v)
    mad_val = float(np.mean(abs_diff))
    p95_ad = float(np.percentile(abs_diff, 95.0))
    p99_ad = float(np.percentile(abs_diff, 99.0))
    maxad_val = float(np.max(abs_diff))

    if ref_max > 0.0:
        rel_diff_pct_1d = (abs_diff / ref_max) * 100.0
        rel_diff_mean = float(np.mean(rel_diff_pct_1d))
        rel_diff_p99 = float(np.percentile(rel_diff_pct_1d, 99.0))
        rel_diff_map = (np.abs(b2d.astype(np.float64) - a2d.astype(np.float64)) / ref_max * 100.0).astype(F32)
        rel_diff_map[~mask] = 0.0
    else:
        rel_diff_mean = rel_diff_p99 = float("nan")
        rel_diff_map = None
        errors["RelDiff"] = "max(Ref) <= 0"

    a8, b8 = _to_shared_8bit(a_v, b_v)
    mse_8bit = metric_mse(a8, b8)
    psnr_8bit = metric_psnr_from_range(mse_8bit, 255.0)

    # ── Group 2: Structural & Perceptual ──────────────────────────────────────
    try:
        ssim_val, ssim_p05, ssim_p01, ssim_map = metric_ssim_matlab_matched(a2d, b2d, dr, mask)
    except Exception as exc:
        errors["SSIM"] = str(exc)
        ssim_val = ssim_p05 = ssim_p01 = float("nan")
        ssim_map = None

    try:
        vif_val = metric_vifp_multiscale(a2d, b2d, dr, mask)
    except Exception as exc:
        errors["VIF_Approx"] = str(exc)
        vif_val = float("nan")

    # ── Group 3: Vector & Intensity Scaling ───────────────────────────────────
    sam_rad = metric_sam_rad(a_v, b_v)
    sam_deg = float(np.degrees(sam_rad)) if np.isfinite(sam_rad) else float("nan")
    bcd_val, bcd_err = metric_bray_curtis_safe(a_v, b_v)
    if bcd_err:
        errors["BCD"] = bcd_err
    mean_diff, lin_slope, lin_intercept, pearson_r = metric_linear_relation(a_v, b_v)

    # ── Group 4: Histogram Overlap ────────────────────────────────────────────
    try:
        hm = metric_histogram_overlap(a_v, b_v, fixed_bounds=hist_fixed_bounds)
    except Exception as exc:
        errors["Hist"] = str(exc)
        hm = {"BC": float("nan"), "BD": float("nan"), "Chi2": float("nan"), "WJS": float("nan")}

    # ── Group 5: No-Reference (Unpaired) ──────────────────────────────────────
    ent1 = metric_entropy(a2d, mask)
    ent2 = metric_entropy(b2d, mask)
    ten1 = metric_tenengrad_norm01(a2d, dr, mask)
    ten2 = metric_tenengrad_norm01(b2d, dr, mask)
    ten_ratio = (ten2 / ten1) if (np.isfinite(ten1) and ten1 > 0.0 and np.isfinite(ten2)) else float("nan")

    brisque1, b_err1 = metric_brisque_optional(a2d)
    brisque2, b_err2 = metric_brisque_optional(b2d)
    if b_err1:
        errors["BRISQUE1"] = b_err1
    if b_err2:
        errors["BRISQUE2"] = b_err2

    # ── Group 6: Basic Stats & ROI Physics ────────────────────────────────────
    mean1, sd1 = float(np.mean(a_v)), float(np.std(a_v))
    mean2, sd2 = float(np.mean(b_v)), float(np.std(b_v))

    r1 = roi1 or {}
    r2 = roi2 or {}
    snr1, sdnr1, cnr1 = r1.get("SNR", float("nan")), r1.get("SDNR", float("nan")), r1.get("CNR", float("nan"))
    snr2, sdnr2, cnr2 = r2.get("SNR", float("nan")), r2.get("SDNR", float("nan")), r2.get("CNR", float("nan"))
    n_sd1, n_sd2 = r1.get("std_noi", float("nan")), r2.get("std_noi", float("nan"))
    noise_ratio = (n_sd2 / n_sd1) if (np.isfinite(n_sd1) and n_sd1 > 0.0 and np.isfinite(n_sd2)) else float("nan")

    diff_map = (b2d.astype(np.float64) - a2d.astype(np.float64)).astype(F32)
    diff_map[~mask] = 0.0

    return {
        # Group 1
        "MSE": mse_val,
        "pSNR_PaperMaxRef": psnr_paper,
        "pSNR_FixedRange": psnr_fixed,
        "FN": fn_val,
        "MAD": mad_val,
        "P95_AD": p95_ad,
        "P99_AD": p99_ad,
        "MaxAD": maxad_val,
        "RelDiff_MeanPct": rel_diff_mean,
        "RelDiff_P99Pct": rel_diff_p99,
        "MSE_8bitShared": mse_8bit,
        "pSNR_8bitShared": psnr_8bit,
        # Group 2
        "SSIM": ssim_val,
        "SSIM_P05": ssim_p05,
        "SSIM_P01": ssim_p01,
        "VIF_Approx": vif_val,
        # Group 3
        "SAM_rad": sam_rad,
        "SAM_deg": sam_deg,
        "BCD": bcd_val,
        "MeanDiff": mean_diff,
        "LinSlope": lin_slope,
        "LinIntercept": lin_intercept,
        "Pearson_r": pearson_r,
        # Group 4
        "BC": hm["BC"],
        "BD": hm["BD"],
        "Chi2": hm["Chi2"],
        "WJS": hm["WJS"],
        # Group 5
        "Entropy1": ent1,
        "Entropy2": ent2,
        "Tenengrad1": ten1,
        "Tenengrad2": ten2,
        "Tenengrad_Ratio": ten_ratio,
        "BRISQUE1": brisque1,
        "BRISQUE2": brisque2,
        # Group 6
        "Mean1": mean1,
        "SD1": sd1,
        "Mean2": mean2,
        "SD2": sd2,
        "SNR1": snr1,
        "SDNR1": sdnr1,
        "CNR1": cnr1,
        "SNR2": snr2,
        "SDNR2": sdnr2,
        "CNR2": cnr2,
        "SNR_PctDelta": _pct_change(snr2, snr1),
        "SDNR_PctDelta": _pct_change(sdnr2, sdnr1),
        "CNR_PctDelta": _pct_change(cnr2, cnr1),
        "NoiseSD_Ratio": noise_ratio,
        # Internals
        "_valid_pct": valid_pct,
        "_ssim_map": ssim_map,
        "_diff_map": diff_map,
        "_rel_diff_map": rel_diff_map,
        "_errors": errors,
        "_method_tag": method_tag,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  White et al. (2025) Shewhart Control-Chart Rules (Table 3 & Fig. 6)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ShewhartPointResult:
    label: str
    value: float
    z_score: float
    is_reference: bool
    triggered_rules: List[int]
    status: str  # "REF" | "GREEN" | "AMBER" | "RED" | "N/A"


@dataclass
class ShewhartSummary:
    ref_mean: float
    ref_sd: float
    ref_n: int
    use_log: bool
    points: List[ShewhartPointResult]


def safe_log_transform(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    pos = np.isfinite(arr) & (arr > 0.0)
    out[pos] = np.log(arr[pos])
    return out


def evaluate_shewhart_rules(
    labels: Sequence[str],
    values: Sequence[float],
    ref_count: int,
    use_log: bool = True,
    external_ref: Optional[Tuple[float, float, int]] = None,
) -> ShewhartSummary:
    """
    Evaluate White et al. (2025) Table 3 Shewhart control rules on exam-level means:
      - Reference baseline: mean & sample SD (ddof=1) of the first `ref_count`
        finite points (or a locked external baseline tuple (mean, sd, n)).
      - Rule 1 (Warning / AMBER): |z| > 2.0
      - Rule 2 (3-SD    / RED)  : |z| > 3.0
      - Rule 3 (2x 2-SD / RED)  : 2 consecutive post-ref exams beyond +/-2 SD (same side)
      - Rule 4 (4x 1-SD / RED)  : 4 consecutive post-ref exams beyond +/-1 SD (same side)
    """
    raw = np.asarray(values, dtype=np.float64)
    transformed = safe_log_transform(raw) if use_log else raw.copy()

    if external_ref is not None:
        ref_mean, ref_sd, ref_n = float(external_ref[0]), float(external_ref[1]), int(external_ref[2])
        ref_end = 0
    else:
        ref_end = max(0, min(int(ref_count), len(transformed)))
        ref_vals = transformed[:ref_end]
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        ref_n = int(ref_vals.size)
        if ref_n >= 2:
            ref_mean = float(np.mean(ref_vals))
            ref_sd = float(np.std(ref_vals, ddof=1))
        elif ref_n == 1:
            ref_mean = float(ref_vals[0])
            ref_sd = float("nan")
        else:
            ref_mean = float("nan")
            ref_sd = float("nan")

    points: List[ShewhartPointResult] = []
    # Consecutive same-side counters for post-reference tests
    consec_2sd_pos = consec_2sd_neg = 0
    consec_1sd_pos = consec_1sd_neg = 0

    for idx, (lbl, val) in enumerate(zip(labels, transformed)):
        is_ref = idx < ref_end
        if not np.isfinite(val) or not np.isfinite(ref_mean) or not np.isfinite(ref_sd) or ref_sd <= 0.0:
            points.append(
                ShewhartPointResult(
                    label=str(lbl),
                    value=float(val),
                    z_score=float("nan"),
                    is_reference=is_ref,
                    triggered_rules=[],
                    status="REF" if is_ref else "N/A",
                )
            )
            if not is_ref:
                consec_2sd_pos = consec_2sd_neg = 0
                consec_1sd_pos = consec_1sd_neg = 0
            continue

        z = float((val - ref_mean) / ref_sd)
        if is_ref:
            points.append(
                ShewhartPointResult(
                    label=str(lbl),
                    value=float(val),
                    z_score=z,
                    is_reference=True,
                    triggered_rules=[],
                    status="REF",
                )
            )
            continue

        # Update consecutive same-side runs
        if z > 2.0:
            consec_2sd_pos += 1
            consec_2sd_neg = 0
        elif z < -2.0:
            consec_2sd_neg += 1
            consec_2sd_pos = 0
        else:
            consec_2sd_pos = consec_2sd_neg = 0

        if z > 1.0:
            consec_1sd_pos += 1
            consec_1sd_neg = 0
        elif z < -1.0:
            consec_1sd_neg += 1
            consec_1sd_pos = 0
        else:
            consec_1sd_pos = consec_1sd_neg = 0

        rules: List[int] = []
        if abs(z) > 2.0:
            rules.append(1)
        if abs(z) > 3.0:
            rules.append(2)
        if consec_2sd_pos >= 2 or consec_2sd_neg >= 2:
            rules.append(3)
        if consec_1sd_pos >= 4 or consec_1sd_neg >= 4:
            rules.append(4)

        if any(r in (2, 3, 4) for r in rules):
            status = "RED"
        elif 1 in rules:
            status = "AMBER"
        else:
            status = "GREEN"

        points.append(
            ShewhartPointResult(
                label=str(lbl),
                value=float(val),
                z_score=z,
                is_reference=False,
                triggered_rules=rules,
                status=status,
            )
        )

    return ShewhartSummary(
        ref_mean=ref_mean,
        ref_sd=ref_sd,
        ref_n=ref_n,
        use_log=use_log,
        points=points,
    )


CHART_PRESETS: List[Tuple[str, List[str]]] = [
    ("Preset: White et al. Core Paired (Fig. 3)", ["pSNR_PaperMaxRef", "SSIM", "VIF_Approx", "SAM_rad"]),
    ("Preset: White et al. Unpaired (Fig. 4)", ["Entropy2", "Tenengrad2", "BRISQUE2"]),
    ("Preset: Focal Artefact Suite", ["SSIM", "SSIM_P05", "SSIM_P01", "P99_AD"]),
    ("Preset: SSIM Local vs Mean (Same Scale)", ["SSIM", "SSIM_P05", "SSIM_P01"]),
    ("Preset: pSNR Definitions (Same Scale)", ["pSNR_PaperMaxRef", "pSNR_FixedRange", "pSNR_8bitShared"]),
    ("Preset: Histogram Overlap (Paper)", ["BC", "BD", "Chi2", "WJS"]),
]


@dataclass
class ScaleCheckResult:
    compatible: bool
    warnings: List[str]
    span_ratio: float
    mag_ratio: float
    polarity_mixed: bool
    summary: str


def _direction_polarity(spec: Optional[MetricSpec]) -> str:
    if spec is None:
        return "other"
    d = spec.direction.lower()
    if d.startswith("higher"):
        return "higher"
    if d.startswith("lower"):
        return "lower"
    return "other"


def check_scale_compatibility(
    metric_series: Dict[str, Sequence[float]],
    specs: Optional[Dict[str, MetricSpec]] = None,
    max_ratio: float = 5.0,
    max_span_ratio: float = 15.0,
) -> ScaleCheckResult:
    """
    Assess whether multiple metric series can be fairly plotted on ONE shared raw/ln Y-axis.

    Flags hard incompatibility when:
      1. Magnitude ratio max(|v|)_hi / max(|v|)_lo > max_ratio (default 5x),
      2. Severe dynamic-span compression: span_hi / span_lo > max_span_ratio (default 15x), or
      3. Value ranges are strictly disjoint with an empty gap wider than their scale.
    Emits soft advisories (without blocking) for moderate span differences (5x..15x, common when
    comparing sensitive vs insensitive metrics on the same [0,1] scale) and mixed polarity.
    """
    spec_map = METRIC_BY_KEY if specs is None else specs
    active: Dict[str, np.ndarray] = {}
    for k, vals in metric_series.items():
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            active[k] = arr

    if len(active) < 2:
        return ScaleCheckResult(
            compatible=True,
            warnings=[],
            span_ratio=1.0,
            mag_ratio=1.0,
            polarity_mixed=False,
            summary="Single active metric (no cross-scale comparison needed).",
        )

    mins: Dict[str, float] = {}
    maxs: Dict[str, float] = {}
    spans: Dict[str, float] = {}
    mags: Dict[str, float] = {}
    pols: Dict[str, str] = {}

    for k, arr in active.items():
        lo, hi = float(np.min(arr)), float(np.max(arr))
        mins[k] = lo
        maxs[k] = hi
        spans[k] = hi - lo
        mags[k] = max(abs(lo), abs(hi))
        pols[k] = _direction_polarity(spec_map.get(k))

    warnings: List[str] = []
    compatible = True

    # 1. Magnitude ratio check
    pos_mags = {k: v for k, v in mags.items() if v > 1e-12}
    mag_ratio = 1.0
    if len(pos_mags) >= 2:
        hi_k = max(pos_mags, key=pos_mags.get)  # type: ignore[arg-type]
        lo_k = min(pos_mags, key=pos_mags.get)  # type: ignore[arg-type]
        mag_ratio = pos_mags[hi_k] / pos_mags[lo_k]
        if mag_ratio > max_ratio:
            compatible = False
            warnings.append(
                f"Magnitude mismatch ({mag_ratio:.1f}x > {max_ratio:g}x): "
                f"{hi_k} (max |v|={pos_mags[hi_k]:.4g}) vs {lo_k} (max |v|={pos_mags[lo_k]:.4g})."
            )

    # 2. Dynamic span ratio check (hard fail > max_span_ratio; advisory between max_ratio and max_span_ratio)
    pos_spans = {k: v for k, v in spans.items() if v > 1e-12}
    span_ratio = 1.0
    if len(pos_spans) >= 2:
        hi_sk = max(pos_spans, key=pos_spans.get)  # type: ignore[arg-type]
        lo_sk = min(pos_spans, key=pos_spans.get)  # type: ignore[arg-type]
        span_ratio = pos_spans[hi_sk] / pos_spans[lo_sk]
        if span_ratio > max_span_ratio:
            compatible = False
            warnings.append(
                f"Severe span compression ({span_ratio:.1f}x > {max_span_ratio:g}x): "
                f"{hi_sk} (span={pos_spans[hi_sk]:.4g}) flattens {lo_sk} (span={pos_spans[lo_sk]:.4g})."
            )
        elif span_ratio > max_ratio:
            warnings.append(
                f"Moderate span difference ({span_ratio:.1f}x): {hi_sk} varies much more than {lo_sk}; "
                "use Z-Score Overlay to compare subtle SD shifts."
            )

    # 3. Disjoint range gap check (e.g., ln(SSIM) around -0.4 vs ln(pSNR) around +3.1)
    highest_min_k = max(mins, key=mins.get)  # type: ignore[arg-type]
    lowest_max_k = min(maxs, key=maxs.get)  # type: ignore[arg-type]
    gap = mins[highest_min_k] - maxs[lowest_max_k]
    avg_span = float(np.mean(list(spans.values())))
    ref_scale = max(avg_span, 0.25 * max(mags.values(), default=1.0), 1e-9)
    if gap > ref_scale:
        compatible = False
        warnings.append(
            f"Disjoint value bands (gap={gap:.4g}): "
            f"{lowest_max_k} [{mins[lowest_max_k]:.3g}..{maxs[lowest_max_k]:.3g}] vs "
            f"{highest_min_k} [{mins[highest_min_k]:.3g}..{maxs[highest_min_k]:.3g}]."
        )

    # 4. Polarity direction advisory
    higher_keys = [k for k, p in pols.items() if p == "higher"]
    lower_keys = [k for k, p in pols.items() if p == "lower"]
    polarity_mixed = bool(higher_keys and lower_keys)
    if polarity_mixed:
        warnings.append(
            f"Opposite directions: Higher=closer ({', '.join(higher_keys[:3])}) "
            f"mixed with Lower=closer ({', '.join(lower_keys[:3])})."
        )

    if compatible and not warnings:
        summary = f"Scale check PASS (mag ratio {mag_ratio:.2f}x, span ratio {span_ratio:.2f}x)."
    elif compatible:
        summary = (
            f"Scale check PASS with note (mag {mag_ratio:.2f}x, span {span_ratio:.2f}x)."
        )
    else:
        summary = (
            f"Scale check FAIL ({len(warnings)} issue(s)) — use Z-Score Overlay or Stacked Subplots "
            "for a fair comparison."
        )

    return ScaleCheckResult(
        compatible=compatible,
        warnings=warnings,
        span_ratio=span_ratio,
        mag_ratio=mag_ratio,
        polarity_mixed=polarity_mixed,
        summary=summary,
    )


def select_scale_compatible_subset(
    anchor_key: str,
    metric_series: Dict[str, Sequence[float]],
    specs: Optional[Dict[str, MetricSpec]] = None,
    max_ratio: float = 5.0,
) -> List[str]:
    """Return subset of metrics compatible on a single raw/ln axis with `anchor_key`."""
    if anchor_key not in metric_series:
        return []
    kept = [anchor_key]
    for key in metric_series:
        if key == anchor_key:
            continue
        candidate = {k: metric_series[k] for k in kept + [key]}
        if check_scale_compatibility(candidate, specs=specs, max_ratio=max_ratio).compatible:
            kept.append(key)
    return kept


# ═══════════════════════════════════════════════════════════════════════════════
#  Interpretability Engine: Traffic-Light Scorecard, Signatures & Hotspots
# ═══════════════════════════════════════════════════════════════════════════════

SHEWHART_RULE_DESCRIPTIONS: Dict[int, str] = {
    1: "Rule 1 (AMBER): Single exam > 2 SD from reference mean",
    2: "Rule 2 (RED): Single exam > 3 SD from reference mean",
    3: "Rule 3 (RED): 2 consecutive post-ref exams > 2 SD on same side",
    4: "Rule 4 (RED): 4 consecutive post-ref exams > 1 SD on same side",
}


def back_transform_value(value: float, use_log: bool) -> float:
    """Return physical raw value from a possibly ln-transformed control-chart value."""
    if not np.isfinite(value):
        return float("nan")
    if use_log:
        if value > 700.0:
            return float("inf")
        return float(np.exp(value))
    return float(value)


def compute_pct_delta_vs_ref(value: float, ref_mean: float, use_log: bool) -> float:
    """
    Exact physical percentage change vs reference baseline.
      - For ln(IQM): (exp(val - ref_mean) - 1) * 100  (ratio vs reference geometric mean)
      - For linear : (val - ref_mean) / |ref_mean| * 100
    """
    if not (np.isfinite(value) and np.isfinite(ref_mean)):
        return float("nan")
    if use_log:
        diff = value - ref_mean
        if diff > 700.0:
            return float("inf")
        return float((np.exp(diff) - 1.0) * 100.0)
    if abs(ref_mean) <= 1e-12:
        return float("nan")
    return float(((value - ref_mean) / abs(ref_mean)) * 100.0)


@dataclass
class DiagnosisResult:
    headline: str
    flags: List[str]
    details: str
    severity: str  # "ok" | "info" | "warn" | "alert"


def _fget(d: Dict[str, Any], key: str) -> float:
    v = d.get(key)
    if v is None:
        return float("nan")
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def diagnose_pair_metrics(metrics: Dict[str, Any]) -> DiagnosisResult:
    """
    Classify the dominant physical mechanism behind image differences using cross-group
    metric signatures rather than relying on any single metric in isolation.
    """
    ssim = _fget(metrics, "SSIM")
    ssim_p05 = _fget(metrics, "SSIM_P05")
    ssim_p01 = _fget(metrics, "SSIM_P01")
    pearson = _fget(metrics, "Pearson_r")
    slope = _fget(metrics, "LinSlope")
    intercept = _fget(metrics, "LinIntercept")
    mean1 = _fget(metrics, "Mean1")
    sd1 = _fget(metrics, "SD1")
    mad = _fget(metrics, "MAD")
    p99_ad = _fget(metrics, "P99_AD")
    rel_mean = _fget(metrics, "RelDiff_MeanPct")
    rel_p99 = _fget(metrics, "RelDiff_P99Pct")
    bc = _fget(metrics, "BC")
    wjs = _fget(metrics, "WJS")
    ten_ratio = _fget(metrics, "Tenengrad_Ratio")
    noise_ratio = _fget(metrics, "NoiseSD_Ratio")
    cnr_delta = _fget(metrics, "CNR_PctDelta")
    sdnr_delta = _fget(metrics, "SDNR_PctDelta")

    # 1. Identical / negligible difference
    if (
        (np.isfinite(ssim) and ssim >= 0.999)
        and (not np.isfinite(rel_p99) or rel_p99 < 0.1)
        and (not np.isfinite(p99_ad) or p99_ad <= 1e-4)
    ):
        return DiagnosisResult(
            headline="Identical / negligible difference",
            flags=["identical"],
            details="All structural and pixelwise metrics indicate virtually identical images.",
            severity="ok",
        )

    flags: List[str] = []
    notes: List[str] = []

    # 2. Pure global gain or DC intensity scaling (high linear correlation, slope!=1 or intercept shifted)
    ref_scale = max(abs(mean1) if np.isfinite(mean1) else 0.0, sd1 if np.isfinite(sd1) else 0.0, 1.0)
    slope_shift = np.isfinite(slope) and abs(slope - 1.0) > 0.04
    dc_shift = np.isfinite(intercept) and abs(intercept) > 0.03 * ref_scale
    if np.isfinite(pearson) and pearson >= 0.985 and (slope_shift or dc_shift):
        flags.append("global_scaling")
        notes.append(
            f"Global intensity scaling (slope={slope:.3f}, intercept={intercept:+.2f}, Pearson r={pearson:.4f}); "
            "spatial anatomy unchanged — MSE/pSNR shifts are driven mainly by intensity rescaling."
        )

    # 3. Spatial misalignment / slice mismatch (spatially sensitive drops while spatially blind stays high)
    if (
        ((np.isfinite(ssim) and ssim < 0.85) or (np.isfinite(pearson) and pearson < 0.92))
        and (np.isfinite(bc) and bc >= 0.96)
        and (not np.isfinite(wjs) or wjs >= 0.85)
    ):
        flags.append("misalignment")
        notes.append(
            f"Spatial misalignment or slice-pairing mismatch (SSIM={ssim:.3f}, r={pearson:.3f}, "
            f"yet spatially blind histogram overlap BC={bc:.3f} stays high) — check registration or slice match."
        )

    # 4. Focal / localised artefact or AI hallucination (tail drops much more than bulk mean)
    focal_ssim = (
        np.isfinite(ssim) and np.isfinite(ssim_p01) and (ssim - ssim_p01) > 0.12 and ssim >= 0.82
    )
    focal_rel = (
        np.isfinite(rel_p99) and np.isfinite(rel_mean) and rel_p99 > 5.0 * max(rel_mean, 0.5) and rel_p99 > 5.0
    )
    focal_ad = (
        np.isfinite(p99_ad) and np.isfinite(mad) and mad > 0.0 and p99_ad > 8.0 * mad
    )
    if focal_ssim or focal_rel or focal_ad:
        flags.append("focal_artefact")
        parts = []
        if np.isfinite(ssim) and np.isfinite(ssim_p01):
            parts.append(f"mean SSIM={ssim:.3f} vs worst-1% SSIM_P01={ssim_p01:.3f}")
        if np.isfinite(ssim_p05):
            parts.append(f"P05={ssim_p05:.3f}")
        if np.isfinite(rel_p99) and np.isfinite(rel_mean):
            parts.append(f"RelDiff mean={rel_mean:.1f}% vs P99={rel_p99:.1f}%")
        notes.append(
            f"Localised / focal discrepancy ({', '.join(parts)}) — inspect SSIM & Relative-Diff hotspot maps."
        )

    # 5. Over-smoothing / aggressive denoising vs noise amplification
    if np.isfinite(ten_ratio) and ten_ratio < 0.88:
        flags.append("smoothing")
        if np.isfinite(noise_ratio) and noise_ratio < 0.90:
            notes.append(
                f"Over-smoothing / denoising signature (edge sharpness ratio={ten_ratio:.2f}, "
                f"noise SD ratio={noise_ratio:.2f}) — higher SNR/pSNR may mask fine-detail loss."
            )
        else:
            notes.append(f"Edge softening / blur signature (Tenengrad ratio={ten_ratio:.2f}).")
    elif (np.isfinite(noise_ratio) and noise_ratio > 1.15) or (np.isfinite(ten_ratio) and ten_ratio > 1.18):
        flags.append("noise_or_sharpening")
        parts = []
        if np.isfinite(noise_ratio):
            parts.append(f"noise SD ratio={noise_ratio:.2f}")
        if np.isfinite(ten_ratio):
            parts.append(f"Tenengrad ratio={ten_ratio:.2f}")
        notes.append(f"Increased noise or edge sharpening ({', '.join(parts)}).")

    # 6. Contrast / CNR shift
    if (np.isfinite(cnr_delta) and abs(cnr_delta) > 15.0) or (np.isfinite(sdnr_delta) and abs(sdnr_delta) > 15.0):
        flags.append("contrast_shift")
        c_parts = []
        if np.isfinite(cnr_delta):
            c_parts.append(f"CNR {cnr_delta:+.1f}%")
        if np.isfinite(sdnr_delta):
            c_parts.append(f"SDNR {sdnr_delta:+.1f}%")
        notes.append(f"ROI contrast shift ({', '.join(c_parts)}).")

    if not flags:
        if np.isfinite(ssim) and ssim >= 0.95 and (not np.isfinite(rel_mean) or rel_mean < 3.0):
            return DiagnosisResult(
                headline="Minor global variation (close agreement)",
                flags=["minor_variation"],
                details=(
                    f"Close agreement (SSIM={ssim:.4f}"
                    + (f", RelDiff mean={rel_mean:.2f}%" if np.isfinite(rel_mean) else "")
                    + ") with no focal, scaling, or smoothing signature."
                ),
                severity="ok",
            )
        if np.isfinite(ssim) and ssim >= 0.85:
            return DiagnosisResult(
                headline="Moderate diffuse difference (no dominant artefact signature)",
                flags=["moderate_difference"],
                details=(
                    f"Moderate diffuse difference across the evaluation region (SSIM={ssim:.4f}"
                    + (f", Pearson r={pearson:.4f}" if np.isfinite(pearson) else "")
                    + (f", RelDiff mean={rel_mean:.2f}%" if np.isfinite(rel_mean) else "")
                    + ")."
                ),
                severity="info",
            )
        return DiagnosisResult(
            headline="Broad structural / intensity difference",
            flags=["broad_difference"],
            details=(
                f"Substantial diffuse change across the evaluation region (SSIM={ssim:.4f}"
                + (f", Pearson r={pearson:.4f}" if np.isfinite(pearson) else "")
                + (f", RelDiff mean={rel_mean:.2f}%" if np.isfinite(rel_mean) else "")
                + ")."
            ),
            severity="warn",
        )

    label_map = {
        "misalignment": "Spatial misalignment / slice mismatch",
        "focal_artefact": "Localised / focal discrepancy",
        "global_scaling": "Global gain / DC intensity shift",
        "smoothing": "Over-smoothing / denoising",
        "noise_or_sharpening": "Noise / sharpening increase",
        "contrast_shift": "ROI contrast shift",
    }
    headline = " + ".join(label_map.get(f, f) for f in flags[:2])
    sev = "alert" if ("misalignment" in flags or "focal_artefact" in flags) else "warn"
    return DiagnosisResult(
        headline=headline,
        flags=flags,
        details=" ".join(notes),
        severity=sev,
    )


@dataclass
class ExamTrafficLightSummary:
    exam_id: str
    overall_status: str   # "REF" | "GREEN" | "AMBER" | "RED" | "N/A"
    n_red: int
    n_amber: int
    n_green: int
    groups_flagged: int
    groups_total: int
    max_abs_z: float
    max_pct_delta: float
    low_effect_caution: bool
    verdict_text: str
    signature_text: str


def summarize_exam_traffic_light(
    exam_id: str,
    point_by_metric: Dict[str, ShewhartPointResult],
    ref_info_by_metric: Dict[str, Tuple[float, bool]],
    exam_raw_means: Optional[Dict[str, float]] = None,
    min_practical_pct: float = 1.0,
) -> ExamTrafficLightSummary:
    """
    Build an exam-level traffic-light summary across checked metrics while guarding against:
      1. Correlated-metric double counting (tracks distinct metric groups flagged), and
      2. Low-variance baseline false alarms (flags when every AMBER/RED metric has |% delta| < min_practical_pct).
    """
    n_red = n_amber = n_green = 0
    is_ref_any = False
    has_post = False
    active_groups: set = set()
    flagged_groups: set = set()
    abs_zs: List[float] = []
    abs_pcts: List[float] = []
    flagged_pcts: List[float] = []

    for key, pt in point_by_metric.items():
        spec = METRIC_BY_KEY.get(key)
        grp = spec.group if spec else "Other"
        if pt.status == "REF":
            is_ref_any = True
            active_groups.add(grp)
            continue
        if pt.status == "N/A":
            continue
        has_post = True
        active_groups.add(grp)
        if np.isfinite(pt.z_score):
            abs_zs.append(abs(pt.z_score))
        ref_mean, use_log = ref_info_by_metric.get(key, (float("nan"), False))
        pct = compute_pct_delta_vs_ref(pt.value, ref_mean, use_log)
        if np.isfinite(pct):
            abs_pcts.append(abs(pct))
        if pt.status == "RED":
            n_red += 1
            flagged_groups.add(grp)
            if np.isfinite(pct):
                flagged_pcts.append(abs(pct))
        elif pt.status == "AMBER":
            n_amber += 1
            flagged_groups.add(grp)
            if np.isfinite(pct):
                flagged_pcts.append(abs(pct))
        elif pt.status == "GREEN":
            n_green += 1

    max_abs_z = max(abs_zs) if abs_zs else float("nan")
    max_pct = max(abs_pcts) if abs_pcts else float("nan")
    groups_total = len(active_groups)
    groups_flagged = len(flagged_groups)

    if not has_post and is_ref_any:
        overall = "REF"
        low_effect = False
        verdict = "REF (Baseline)"
    elif not has_post:
        overall = "N/A"
        low_effect = False
        verdict = "N/A (Need >=2 ref exams)"
    else:
        if n_red > 0:
            overall = "RED"
        elif n_amber > 0:
            overall = "AMBER"
        else:
            overall = "GREEN"
        low_effect = bool(
            (n_red > 0 or n_amber > 0)
            and flagged_pcts
            and all(p < min_practical_pct for p in flagged_pcts)
        )
        if overall == "GREEN":
            verdict = f"GREEN ({n_green}/{n_green} OK)"
        else:
            grp_note = f"{groups_flagged}/{groups_total} grp" if groups_total > 1 else f"{n_red}R/{n_amber}A"
            caution = f" [<{min_practical_pct:g}% shift]" if low_effect else ""
            verdict = f"{overall} ({grp_note}){caution}"

    sig_text = ""
    if exam_raw_means:
        sig_text = diagnose_pair_metrics(exam_raw_means).headline

    return ExamTrafficLightSummary(
        exam_id=exam_id,
        overall_status=overall,
        n_red=n_red,
        n_amber=n_amber,
        n_green=n_green,
        groups_flagged=groups_flagged,
        groups_total=groups_total,
        max_abs_z=max_abs_z,
        max_pct_delta=max_pct,
        low_effect_caution=low_effect,
        verdict_text=verdict,
        signature_text=sig_text,
    )


def find_worst_hotspot(
    arr: np.ndarray,
    mode: str = "min",
    valid_mask: Optional[np.ndarray] = None,
    frac: float = 0.01,
) -> Optional[Dict[str, Any]]:
    """
    Locate the peak pixel and tight bounding box around the worst `frac` (default 1%)
    pixels in a 2D map (mode='min' for SSIM map, mode='max' for Relative/Signed diff map).
    """
    if arr is None or arr.ndim != 2 or arr.size == 0:
        return None
    a = np.asarray(arr, dtype=np.float64)
    mask = np.isfinite(a)
    if valid_mask is not None and valid_mask.shape == a.shape:
        mask &= valid_mask.astype(bool)
    vals = a[mask]
    if vals.size < 4:
        return None

    if mode == "min":
        thresh = float(np.percentile(vals, frac * 100.0))
        extreme_mask = mask & (a <= thresh)
        work = np.where(mask, a, np.inf)
        flat_idx = int(np.argmin(work))
    else:
        thresh = float(np.percentile(vals, (1.0 - frac) * 100.0))
        extreme_mask = mask & (a >= thresh)
        work = np.where(mask, a, -np.inf)
        flat_idx = int(np.argmax(work))

    peak_r, peak_c = divmod(flat_idx, a.shape[1])
    peak_val = float(a[peak_r, peak_c])

    # Build a focused box around the peak (connected worst-1% pixels within a local radius)
    win = max(6, min(a.shape) // 16)
    r_lo = max(0, peak_r - win)
    r_hi = min(a.shape[0], peak_r + win + 1)
    c_lo = max(0, peak_c - win)
    c_hi = min(a.shape[1], peak_c + win + 1)
    local_ext = np.argwhere(extreme_mask[r_lo:r_hi, c_lo:c_hi])
    if local_ext.size > 0:
        r0 = int(r_lo + np.min(local_ext[:, 0]))
        r1 = int(r_lo + np.max(local_ext[:, 0]) + 1)
        c0 = int(c_lo + np.min(local_ext[:, 1]))
        c1 = int(c_lo + np.max(local_ext[:, 1]) + 1)
    else:
        r0, r1 = max(0, peak_r - 3), min(a.shape[0], peak_r + 4)
        c0, c1 = max(0, peak_c - 3), min(a.shape[1], peak_c + 4)

    # Guarantee at least a 6x6 visible box
    if r1 - r0 < 6:
        pad = (6 - (r1 - r0)) // 2 + 1
        r0, r1 = max(0, r0 - pad), min(a.shape[0], r1 + pad)
    if c1 - c0 < 6:
        pad = (6 - (c1 - c0)) // 2 + 1
        c0, c1 = max(0, c0 - pad), min(a.shape[1], c1 + pad)

    return {
        "peak_r": int(peak_r),
        "peak_c": int(peak_c),
        "peak_val": peak_val,
        "threshold": thresh,
        "bbox": (r0, r1, c0, c1),
    }


def get_dependency_report() -> Dict[str, str]:
    """Collect versions of core, optional, and compressed-DICOM packages."""
    packages = [
        ("numpy", "Core math"),
        ("scipy", "Core signal/image"),
        ("PyQt5", "GUI framework"),
        ("pyqtgraph", "Image/chart viewer"),
        ("pydicom", "DICOM reader"),
        ("skimage", "SSIM & resizing (fallback built-in)"),
        ("PIL", "PNG/JPEG/BMP reader"),
        ("tifffile", "16-bit TIFF reader"),
        ("SimpleITK", "Optional rigid registration"),
        ("brisque", "Optional BRISQUE unpaired metric"),
        ("pylibjpeg", "Optional compressed DICOM"),
        ("pyjpegls", "Optional JPEG-LS DICOM"),
        ("gdcm", "Optional GDCM DICOM decoder"),
    ]
    report: Dict[str, str] = {}
    for mod_name, role in packages:
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", getattr(mod, "VERSION", "installed"))
            report[f"{mod_name} ({role})"] = f"OK ({ver})"
        except ImportError:
            report[f"{mod_name} ({role})"] = "MISSING"
    return report


# ═══════════════════════════════════════════════════════════════════════════════
#  GUI Layer (Defined only when PyQt5 & pyqtgraph are available)
# ═══════════════════════════════════════════════════════════════════════════════

if HAVE_PYQT5 and HAVE_PYQTGRAPH:

    class MetricGuideDialog(QDialog):
        """Displays grouped metric provenance, direction, and mathematical relationships."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Metric Groups, Relationships & White et al. (2025) Provenance")
            self.resize(1120, 620)
            layout = QVBoxLayout()

            intro = QLabel(
                "All 14 IQMs from White et al. (MAGMA 2025) are retained alongside local extensions. "
                "Metrics are grouped to expose mathematical redundancies and highlight where this "
                "Python implementation matches, approximates, or extends the MATLAB paper."
            )
            intro.setWordWrap(True)
            layout.addWidget(intro)

            table = QTableWidget(len(METRIC_CATALOG), 6)
            table.setHorizontalHeaderLabels([
                "Group", "Metric", "Provenance", "Type", "Direction", "Relationship / Notes"
            ])
            prov_colors = {
                "Paper-Match": QColor(215, 245, 220),
                "Paper-Approx": QColor(255, 243, 205),
                "Extension": QColor(225, 238, 255),
            }
            for r, spec in enumerate(METRIC_CATALOG):
                vals = [
                    spec.group,
                    spec.key,
                    spec.provenance,
                    "Paired" if spec.paired else "Unpaired/ROI",
                    spec.direction,
                    spec.relationship,
                ]
                for c, text in enumerate(vals):
                    item = QTableWidgetItem(text)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    if c == 2 and spec.provenance in prov_colors:
                        item.setBackground(prov_colors[spec.provenance])
                    table.setItem(r, c, item)

            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            table.horizontalHeader().setStretchLastSection(True)
            layout.addWidget(table)

            btn_row = QHBoxLayout()
            export_btn = QPushButton("Export Metric Guide CSV")
            export_btn.clicked.connect(self._export_guide)
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(self.accept)
            btn_row.addStretch()
            btn_row.addWidget(export_btn)
            btn_row.addWidget(close_btn)
            layout.addLayout(btn_row)
            self.setLayout(layout)

        def _export_guide(self):
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Metric Guide CSV", "metric_guide_white2025.csv", "CSV Files (*.csv)"
            )
            if not path:
                return
            try:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["Group", "Metric", "Provenance", "Paired", "LogEligible", "Direction", "Relationship"])
                    for m in METRIC_CATALOG:
                        w.writerow([m.group, m.key, m.provenance, m.paired, m.log_eligible, m.direction, m.relationship])
                QMessageBox.information(self, "Exported", f"Saved metric guide to {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))


    class DiagnosticsDialog(QDialog):
        """Dependency versions and active image / DICOM transfer-syntax inspector."""

        def __init__(self, img1: Optional[LoadedImage], img2: Optional[LoadedImage], parent=None):
            super().__init__(parent)
            self.setWindowTitle("Environment & Image Diagnostics")
            self.resize(780, 560)
            layout = QVBoxLayout()
            txt = QTextEdit()
            txt.setReadOnly(True)
            txt.setFont(QFont("Courier New", 9))

            lines = [f"Tool Version: {TOOL_VERSION}", f"Python: {sys.version.split()[0]}", ""]
            lines.append("── Package Availability ─────────────────────────────────────────")
            for k, v in get_dependency_report().items():
                lines.append(f"  {k:<48s} : {v}")

            lines.append("")
            lines.append("── Loaded Slice Diagnostics ─────────────────────────────────────")
            for tag, img in (("Series 1 (Reference)", img1), ("Series 2 (Test/Current)", img2)):
                lines.append(f"  [{tag}]")
                if img is None:
                    lines.append("    Not loaded")
                    continue
                lines.append(f"    File            : {img.filepath}")
                lines.append(f"    Format / Domain : {img.fmt} / {img.domain}")
                lines.append(f"    Shape / Bits    : {img.pixels.shape} / {img.bits_stored}-bit (suggested R={img.suggested_range:g})")
                lines.append(f"    Modality / Photo: {img.modality or 'N/A'} / {img.photometric}")
                lines.append(f"    Rescale / Units : {img.rescale_info} / {img.units or 'unspecified'}")
                lines.append(f"    Transfer Syntax : {img.transfer_syntax or 'N/A'}")
                lines.append(f"    Pixel Spacing   : {img.pixel_spacing}")
                lines.append(f"    Padding Masked  : {img.padding_excluded_count} px")
                lines.append(f"    Value Min / Max : {float(np.nanmin(img.pixels)):.3f} .. {float(np.nanmax(img.pixels)):.3f}")
                if img.notes:
                    lines.append(f"    Notes           : {'; '.join(img.notes)}")

            txt.setPlainText("\n".join(lines))
            layout.addWidget(txt)
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(self.accept)
            layout.addWidget(close_btn)
            self.setLayout(layout)


    class QuickGuideDialog(QDialog):
        """In-app quick reference covering workflow, traffic-light rules, and metric interpretation."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle(f"Quick User Guide — Image Series Comparison & AI-QC Tool ({TOOL_VERSION})")
            self.resize(860, 660)
            layout = QVBoxLayout()
            txt = QTextEdit()
            txt.setReadOnly(True)
            txt.setFont(QFont("Courier New", 9))
            txt.setPlainText(
                "QUICK USER GUIDE — IMAGE SERIES COMPARISON & AI-QC TOOL\n"
                "======================================================================\n\n"
                "1. SINGLE-SLICE EXPLORATION (COMPARE TWO SIMILAR IMAGES)\n"
                "   - Load Series 1 (Reference, e.g. standard clinical recon) and Series 2 (Test / AI recon).\n"
                "   - Supported formats: single-frame DICOM (.dcm), 16-bit TIFF, PNG, JPEG, BMP.\n"
                "   - Verify 'Locked Comparison Range (R)': keep R fixed across a cohort\n"
                "     (e.g. 4095 for 12-bit MR/CT, 255 for 8-bit PNG).\n"
                "   - Evaluation Region:\n"
                "       * Central 1/3 ROI (White et al. 2025): automatic 1/3 x 1/3 central crop\n"
                "         (214x214 on 640x640), avoiding background air borders.\n"
                "       * Manual Signal ROI: uses the draggable Blue box.\n"
                "       * Full Image: uses all valid non-padded overlap pixels.\n"
                "   - Tick 'SSIM map' and 'Relative diff % map (Fig. 5)' to display spatial maps\n"
                "     with an automatic magenta hotspot box around the worst-1% discrepancy.\n"
                "   - Click 'Analyze Current Slice' and read the Physical-Signature Diagnosis bar\n"
                "     at the bottom of the main window.\n\n"
                "2. MULTI-EXAM QC MONITORING (WHITE ET AL. 2025 WORKFLOW)\n"
                "   - Load each exam pair and click 'Analyze Entire Series (Batch)' with a unique ExamID.\n"
                "   - Open 'Control Charts' -> set 'Ref exams (N)' to the number of baseline exams\n"
                "     (first N exams lock the mean and SD; or click 'Save Baseline' to lock as JSON\n"
                "     and 'Load Baseline' in future sessions).\n"
                "   - White et al. Table 3 Traffic-Light Rules (evaluated on post-reference exams):\n"
                "       * BLUE  (REF)  : Baseline reference cohort exam.\n"
                "       * GREEN (OK)   : Within +/-2 SD and no consecutive drift rule triggered.\n"
                "       * AMBER (R1)   : Rule 1 — single exam beyond +/-2 SD.\n"
                "       * RED   (R2-4) : Rule 2 (>3 SD), Rule 3 (2 consecutive >2 SD same side),\n"
                "                        or Rule 4 (4 consecutive >1 SD same side).\n\n"
                "3. MULTI-METRIC CHARTS & TRAFFIC-LIGHT MATRIX\n"
                "   - Pick a Preset (e.g. White et al. Core Paired, Focal Artefact Suite) or Metric Group.\n"
                "   - Tab 1 (Control Charts & Trends) offers three fair multi-metric layouts:\n"
                "       * Stacked Subplots: White et al. Fig. 3-4 layout (linked X-axis, own Y-axes).\n"
                "       * Z-Score Overlay : Dimensionless SD units; tick 'Plot |z|' to compare\n"
                "                           opposite-direction metrics by departure magnitude.\n"
                "       * Raw / ln Overlay: Scale-checked; blocks misleading squashed overlays.\n"
                "   - Tab 2 (Traffic-Light Matrix) shows Exam x Metric cells with z-score AND physical\n"
                "     % change from reference, plus:\n"
                "       * Group count (e.g. 1/4 grp vs 3/4 grp) to avoid correlated-metric double counting.\n"
                "       * Low-effect caution ([<1% shift]) when a tiny baseline SD turns a physically\n"
                "         trivial shift RED.\n"
                "       * Per-exam Physical Signature (focal artefact, smoothing, gain shift, misalignment).\n"
                "       * 'Export Traffic-Light CSV' for QA logs and reports.\n\n"
                "4. KEY INTERPRETATION REMINDERS\n"
                "   - Always check % Delta alongside z-score: statistical != clinical relevance.\n"
                "   - If SSIM/MSE fail while spatially blind BC/WJS stay high, check slice alignment\n"
                "     before blaming image reconstruction.\n"
                "   - If global SSIM stays high while SSIM_P01 plunges, inspect the magenta hotspot box\n"
                "     on the SSIM / Relative-Diff map to see if a focal artefact sits on anatomy.\n"
            )
            layout.addWidget(txt)
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(self.accept)
            layout.addWidget(close_btn)
            self.setLayout(layout)


    class ChartWindow(QMainWindow):
        """
        Multi-metric live control chart & comparison window supporting:
          1. Presets (White et al. Fig. 3/4, Focal Artefact, Same-Scale suites) & 6 metric groups
          2. Three fair multi-metric comparison layouts:
             - Stacked Subplots (White et al. Fig. 3-4): linked X-axis, independent native/ln Y-axes
             - Z-Score Overlay (Standardised SD Units): dimensionless z = (y - mu_ref) / sd_ref
             - Raw / ln Overlay (Scale-Checked): blocks unfair squashed overlays via
               check_scale_compatibility() unless explicitly overridden
          3. Live Sensitivity & QC Rules Summary Table ranked by Peak Post-Ref |z|
          4. Per-exam box plots, locked Reference Cohort JSON save/load, Running & Legacy modes
        """

        # Colour-blind-safe Okabe-Ito palette for multi-metric overlays
        _SERIES_COLORS: List[Tuple[int, int, int]] = [
            (0, 114, 178),    # Blue
            (213, 94, 0),     # Vermilion
            (0, 158, 115),    # Bluish green
            (204, 121, 167),  # Reddish purple
            (230, 159, 0),    # Orange
            (86, 180, 233),   # Sky blue
            (60, 60, 60),     # Dark charcoal
            (130, 90, 44),    # Brown
        ]
        _SERIES_SYMBOLS: List[str] = ["o", "s", "t", "d", "+", "x", "t1", "star"]

        def __init__(self, measurements_ref: List[List[str]], parent=None):
            super().__init__(parent)
            self.setWindowTitle("Multi-Metric Control Charts — White et al. (2025)")
            self.resize(1260, 780)
            self._data = measurements_ref
            self._external_baselines: Dict[str, Tuple[float, float, int, bool]] = {}
            self._plot_widgets: List[Any] = []
            self._preset_map: Dict[str, List[str]] = {name: keys for name, keys in CHART_PRESETS}
            self._init_ui()

        def _init_ui(self):
            central = QWidget()
            self.setCentralWidget(central)
            outer_layout = QHBoxLayout()

            h_split = QSplitter(Qt.Horizontal)

            # ── Left pane: Preset/Group selector + checkable metric list ──
            left_box = QWidget()
            left_layout = QVBoxLayout()
            left_layout.setContentsMargins(4, 4, 4, 4)

            left_layout.addWidget(QLabel("Preset or Metric Group:"))
            self.group_combo = QComboBox()
            for preset_name, _ in CHART_PRESETS:
                self.group_combo.addItem(preset_name)
            seen_groups: List[str] = []
            for m in METRIC_CATALOG:
                if m.group not in seen_groups:
                    seen_groups.append(m.group)
                    self.group_combo.addItem(f"Group: {m.group}")
            self.group_combo.addItem("All Metrics (Custom)")
            self.group_combo.currentIndexChanged.connect(self._populate_metric_list)
            left_layout.addWidget(self.group_combo)

            self.checked_count_lbl = QLabel("Checked: 0")
            self.checked_count_lbl.setStyleSheet("font-size: 11px; color: #444;")
            left_layout.addWidget(self.checked_count_lbl)

            self.metric_list = QListWidget()
            self.metric_list.itemChanged.connect(self._on_metric_check_changed)
            left_layout.addWidget(self.metric_list, stretch=1)

            btn_row1 = QHBoxLayout()
            sel_all_btn = QPushButton("Select All")
            sel_all_btn.clicked.connect(lambda: self._set_all_checked(True))
            btn_row1.addWidget(sel_all_btn)

            clear_btn = QPushButton("Clear")
            clear_btn.clicked.connect(lambda: self._set_all_checked(False))
            btn_row1.addWidget(clear_btn)
            left_layout.addLayout(btn_row1)

            compat_btn = QPushButton("Filter Scale-Compatible Only")
            compat_btn.setToolTip(
                "Keep only metrics whose value range & span are compatible on a single raw/ln axis "
                "with the first checked metric."
            )
            compat_btn.clicked.connect(self._filter_scale_compatible)
            left_layout.addWidget(compat_btn)

            left_box.setLayout(left_layout)
            left_box.setMinimumWidth(260)
            left_box.setMaximumWidth(360)
            h_split.addWidget(left_box)

            # ── Right pane: Controls + Status + Plots + Sensitivity Table ──
            right_box = QWidget()
            right_layout = QVBoxLayout()
            right_layout.setContentsMargins(4, 4, 4, 4)

            # Row 1: Chart Mode & Multi-Metric Layout
            r1 = QHBoxLayout()
            r1.addWidget(QLabel("Chart Mode:"))
            self.mode_combo = QComboBox()
            self.mode_combo.addItems([
                "Shewhart Control Chart (White et al. 2025)",
                "Running Chart (Per-Row)",
                "Legacy +/-5% & +/-10% Bands (Drifting Mean)",
            ])
            self.mode_combo.currentIndexChanged.connect(self.refresh)
            r1.addWidget(self.mode_combo)

            r1.addWidget(QLabel("Multi-Metric Layout:"))
            self.layout_combo = QComboBox()
            self.layout_combo.addItems([
                "Stacked Subplots (White et al. Fig. 3-4)",
                "Z-Score Overlay (Standardised SD Units)",
                "Raw / ln Overlay (Scale-Checked)",
            ])
            self.layout_combo.currentIndexChanged.connect(self._on_layout_changed)
            r1.addWidget(self.layout_combo)
            r1.addStretch()
            right_layout.addLayout(r1)

            # Row 2: Transform, boxplots, |z|, scale override, reference cohort controls
            r2 = QHBoxLayout()
            self.log_cb = QCheckBox("ln(IQM) (paper)")
            self.log_cb.setChecked(True)
            self.log_cb.toggled.connect(self.refresh)
            r2.addWidget(self.log_cb)

            self.boxplot_cb = QCheckBox("Per-exam box plots")
            self.boxplot_cb.setChecked(True)
            self.boxplot_cb.toggled.connect(self.refresh)
            r2.addWidget(self.boxplot_cb)

            self.abs_z_cb = QCheckBox("Plot |z| (effect size)")
            self.abs_z_cb.setToolTip(
                "Compare opposite-direction metrics (e.g. SSIM vs SAM) by pure departure magnitude."
            )
            self.abs_z_cb.setChecked(False)
            self.abs_z_cb.toggled.connect(self.refresh)
            r2.addWidget(self.abs_z_cb)

            self.override_scale_cb = QCheckBox("Override scale check")
            self.override_scale_cb.setToolTip(
                "Allow Raw / ln Overlay even when metrics have incompatible ranges or spans."
            )
            self.override_scale_cb.setChecked(False)
            self.override_scale_cb.toggled.connect(self.refresh)
            r2.addWidget(self.override_scale_cb)

            r2.addWidget(QLabel("Ref exams (N):"))
            self.ref_n_spin = QSpinBox()
            self.ref_n_spin.setRange(2, 500)
            self.ref_n_spin.setValue(5)
            self.ref_n_spin.valueChanged.connect(self.refresh)
            r2.addWidget(self.ref_n_spin)

            save_base_btn = QPushButton("Save Baseline")
            save_base_btn.setToolTip("Lock current reference cohort mean & SD to JSON.")
            save_base_btn.clicked.connect(self._save_baseline_json)
            r2.addWidget(save_base_btn)

            load_base_btn = QPushButton("Load Baseline")
            load_base_btn.clicked.connect(self._load_baseline_json)
            r2.addWidget(load_base_btn)

            clear_base_btn = QPushButton("Clear Baseline")
            clear_base_btn.clicked.connect(self._clear_loaded_baseline)
            r2.addWidget(clear_base_btn)
            r2.addStretch()
            right_layout.addLayout(r2)

            # Status / Scale-Check Banner + quick-switch action buttons
            banner_row = QHBoxLayout()
            self.status_lbl = QLabel("Add measurements to populate chart.")
            self.status_lbl.setWordWrap(True)
            self._set_banner_style("info")
            banner_row.addWidget(self.status_lbl, stretch=1)

            self.quick_z_btn = QPushButton("Switch to Z-Score Overlay")
            self.quick_z_btn.clicked.connect(lambda: self.layout_combo.setCurrentIndex(1))
            self.quick_z_btn.setVisible(False)
            banner_row.addWidget(self.quick_z_btn)

            self.quick_stack_btn = QPushButton("Switch to Stacked Subplots")
            self.quick_stack_btn.clicked.connect(lambda: self.layout_combo.setCurrentIndex(0))
            self.quick_stack_btn.setVisible(False)
            banner_row.addWidget(self.quick_stack_btn)
            right_layout.addLayout(banner_row)

            # Tabs: (1) Control Charts & Sensitivity Table, (2) Exam x Metric Traffic-Light Matrix
            self.right_tabs = QTabWidget()

            # Tab 1: Vertical splitter with scrollable plots on top, Sensitivity & Rules summary table below
            tab_charts = QWidget()
            tab_charts_layout = QVBoxLayout()
            tab_charts_layout.setContentsMargins(0, 4, 0, 0)

            v_split = QSplitter(Qt.Vertical)

            self.scroll_area = QScrollArea()
            self.scroll_area.setWidgetResizable(True)
            self.scroll_area.setFrameShape(QFrame.NoFrame)
            self.plot_container = QWidget()
            self.plot_vbox = QVBoxLayout()
            self.plot_vbox.setContentsMargins(0, 0, 0, 0)
            self.plot_vbox.setSpacing(6)
            self.plot_container.setLayout(self.plot_vbox)
            self.scroll_area.setWidget(self.plot_container)
            v_split.addWidget(self.scroll_area)

            self.summary_table = QTableWidget(0, 7)
            self.summary_table.setHorizontalHeaderLabels([
                "Metric", "Provenance", "Direction", "Ref Mean +/- SD",
                "Peak Post-Ref |z|", "Peak % Delta", "Post-Ref Status & Rules",
            ])
            self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            self.summary_table.horizontalHeader().setStretchLastSection(True)
            self.summary_table.setEditTriggers(QTableWidget.NoEditTriggers)
            self.summary_table.setMinimumHeight(110)
            v_split.addWidget(self.summary_table)

            v_split.setSizes([500, 160])
            tab_charts_layout.addWidget(v_split)
            tab_charts.setLayout(tab_charts_layout)
            self.right_tabs.addTab(tab_charts, "Control Charts && Trends")

            # Tab 2: White et al. Fig. 6 style Exam x Metric Traffic-Light Matrix
            tab_tl = QWidget()
            tab_tl_layout = QVBoxLayout()
            tab_tl_layout.setContentsMargins(4, 6, 4, 4)

            tl_bar = QHBoxLayout()
            self.tl_summary_lbl = QLabel("Traffic-Light Scorecard (White et al. Table 3 / Fig. 6)")
            self.tl_summary_lbl.setWordWrap(True)
            self.tl_summary_lbl.setStyleSheet(
                "padding: 5px; background: #f3f5f8; border: 1px solid #d0d7de; font-size: 11px;"
            )
            tl_bar.addWidget(self.tl_summary_lbl, stretch=1)

            tl_bar.addWidget(QLabel("Min practical %:"))
            self.min_pct_spin = QDoubleSpinBox()
            self.min_pct_spin.setRange(0.0, 50.0)
            self.min_pct_spin.setDecimals(1)
            self.min_pct_spin.setSingleStep(0.5)
            self.min_pct_spin.setValue(1.0)
            self.min_pct_spin.setToolTip(
                "If every AMBER/RED metric on an exam shifts by less than this % physically, "
                "mark '[<X% shift]' to flag possible low-variance baseline false alarms."
            )
            self.min_pct_spin.valueChanged.connect(self.refresh)
            tl_bar.addWidget(self.min_pct_spin)

            export_tl_btn = QPushButton("Export Traffic-Light CSV")
            export_tl_btn.clicked.connect(self._export_traffic_light_csv)
            tl_bar.addWidget(export_tl_btn)
            tab_tl_layout.addLayout(tl_bar)

            self.traffic_table = QTableWidget(0, 3)
            self.traffic_table.setHorizontalHeaderLabels([
                "Exam ID", "Overall Verdict", "Physical Signature",
            ])
            self.traffic_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            self.traffic_table.horizontalHeader().setStretchLastSection(False)
            self.traffic_table.setEditTriggers(QTableWidget.NoEditTriggers)
            tab_tl_layout.addWidget(self.traffic_table, stretch=1)

            tl_legend = QLabel(
                "Legend: BLUE = Reference baseline | GREEN = OK (within +/-2 SD) | "
                "AMBER = Rule 1 (>2 SD) | RED = Rule 2 (>3 SD), Rule 3 (2x >2 SD same side), "
                "or Rule 4 (4x >1 SD same side). Hover any cell for raw value, ln value, % delta, and rule details."
            )
            tl_legend.setWordWrap(True)
            tl_legend.setStyleSheet("color: #555; font-size: 10px;")
            tab_tl_layout.addWidget(tl_legend)

            tab_tl.setLayout(tab_tl_layout)
            self.right_tabs.addTab(tab_tl, "Traffic-Light Matrix (Exam x Metric)")

            right_layout.addWidget(self.right_tabs, stretch=1)

            right_box.setLayout(right_layout)
            h_split.addWidget(right_box)
            h_split.setSizes([285, 975])

            outer_layout.addWidget(h_split)
            central.setLayout(outer_layout)

            self._update_option_enabled_states()
            self._populate_metric_list()

        def _set_banner_style(self, kind: str):
            styles = {
                "info": "padding: 6px; background: #f3f5f8; border: 1px solid #d0d7de; font-size: 11px;",
                "pass": "padding: 6px; background: #eaf7ee; border: 1px solid #6cc080; font-size: 11px; color: #164d26;",
                "warn": "padding: 6px; background: #fff7e6; border: 1px solid #e0a020; font-size: 11px; color: #664200;",
                "fail": "padding: 6px; background: #fdecec; border: 1px solid #d86060; font-size: 11px; color: #7a1414;",
            }
            self.status_lbl.setStyleSheet(styles.get(kind, styles["info"]))

        def _update_option_enabled_states(self):
            lay = self.layout_combo.currentIndex()
            self.abs_z_cb.setEnabled(lay == 1)
            self.override_scale_cb.setEnabled(lay == 2)
            self.boxplot_cb.setEnabled(lay == 0 and self.mode_combo.currentIndex() == 0)

        def _on_layout_changed(self, *_args):
            self._update_option_enabled_states()
            self.refresh()

        def _populate_metric_list(self, *_args):
            choice = self.group_combo.currentText()
            if choice in self._preset_map:
                keys = [k for k in self._preset_map[choice] if k in METRIC_BY_KEY]
                auto_check_limit = len(keys)
            elif choice.startswith("Group: "):
                grp = choice[len("Group: "):]
                keys = [m.key for m in METRIC_CATALOG if m.group == grp]
                auto_check_limit = len(keys) if len(keys) <= 7 else 4
            else:
                keys = [m.key for m in METRIC_CATALOG]
                auto_check_limit = 4

            self.metric_list.blockSignals(True)
            self.metric_list.clear()
            for idx, key in enumerate(keys):
                spec = METRIC_BY_KEY[key]
                item = QListWidgetItem(f"{key}  [{spec.provenance}]")
                item.setData(Qt.UserRole, key)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if idx < auto_check_limit else Qt.Unchecked)
                item.setToolTip(f"{spec.group}\nDirection: {spec.direction}\n{spec.relationship}")
                self.metric_list.addItem(item)
            self.metric_list.blockSignals(False)
            self._update_checked_count()
            self.refresh()

        def _selected_metric_keys(self) -> List[str]:
            selected: List[str] = []
            for i in range(self.metric_list.count()):
                item = self.metric_list.item(i)
                if item.checkState() == Qt.Checked:
                    key = item.data(Qt.UserRole)
                    if key:
                        selected.append(str(key))
            return selected

        def _update_checked_count(self):
            sel = self._selected_metric_keys()
            self.checked_count_lbl.setText(f"Checked: {len(sel)} / {self.metric_list.count()}")

        def _on_metric_check_changed(self, _item):
            self._update_checked_count()
            self.refresh()

        def _set_all_checked(self, checked: bool):
            state = Qt.Checked if checked else Qt.Unchecked
            self.metric_list.blockSignals(True)
            for i in range(self.metric_list.count()):
                self.metric_list.item(i).setCheckState(state)
            self.metric_list.blockSignals(False)
            self._update_checked_count()
            self.refresh()

        def _filter_scale_compatible(self):
            selected = self._selected_metric_keys()
            if len(selected) < 2:
                self._set_banner_style("info")
                self.status_lbl.setText("Check at least 2 metrics before filtering for scale compatibility.")
                return
            series_map = self._collect_plotted_series_for_scale_check(selected)
            if len(series_map) < 2:
                self._set_banner_style("info")
                self.status_lbl.setText("Need finite data for at least 2 checked metrics to compare scales.")
                return

            # Prefer the currently highlighted checked item as anchor; otherwise pick the largest compatible cluster
            curr = self.metric_list.currentItem()
            curr_key = (
                str(curr.data(Qt.UserRole))
                if (curr is not None and curr.checkState() == Qt.Checked and curr.data(Qt.UserRole) in series_map)
                else None
            )
            if curr_key is not None:
                anchor = curr_key
                best_kept = select_scale_compatible_subset(anchor, series_map, specs=METRIC_BY_KEY)
            else:
                best_kept: List[str] = []
                anchor = next((k for k in selected if k in series_map), next(iter(series_map)))
                for cand in selected:
                    if cand not in series_map:
                        continue
                    sub = select_scale_compatible_subset(cand, series_map, specs=METRIC_BY_KEY)
                    if len(sub) > len(best_kept):
                        best_kept = sub
                        anchor = cand

            kept = set(best_kept)
            dropped = [k for k in selected if k not in kept]

            self.metric_list.blockSignals(True)
            for i in range(self.metric_list.count()):
                item = self.metric_list.item(i)
                key = item.data(Qt.UserRole)
                if item.checkState() == Qt.Checked and key not in kept:
                    item.setCheckState(Qt.Unchecked)
            self.metric_list.blockSignals(False)
            self._update_checked_count()
            self.refresh()
            if dropped:
                self._set_banner_style("pass")
                self.status_lbl.setText(
                    f"Kept {len(kept)} metric(s) compatible with {anchor}; "
                    f"unchecked mismatched scale(s): {', '.join(dropped)}."
                )

        def _clear_plots(self):
            for w in self._plot_widgets:
                self.plot_vbox.removeWidget(w)
                w.setParent(None)
                w.deleteLater()
            self._plot_widgets.clear()
            while self.plot_vbox.count():
                item = self.plot_vbox.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.setParent(None)
                    w.deleteLater()

        def _new_plot_widget(self, min_height: int = 210) -> Any:
            pw = pg.PlotWidget()
            pw.setBackground("w")
            pw.showGrid(x=True, y=True, alpha=0.25)
            pw.setMinimumHeight(min_height)
            self.plot_vbox.addWidget(pw)
            self._plot_widgets.append(pw)
            return pw

        def _extract_exam_groups(self, col_name: str) -> List[Tuple[str, List[float]]]:
            """Group finite values by ExamID preserving order of first appearance."""
            ci = COL_INDEX.get(col_name, -1)
            ei = COL_INDEX["ExamID"]
            if ci < 0:
                return []
            ordered_ids: List[str] = []
            buckets: Dict[str, List[float]] = {}
            for i, row in enumerate(self._data):
                exam_id = row[ei] if ei < len(row) and row[ei] else f"Row_{i+1}"
                try:
                    v = float(row[ci])
                except (ValueError, TypeError, IndexError):
                    continue
                if not np.isfinite(v):
                    continue
                if exam_id not in buckets:
                    ordered_ids.append(exam_id)
                    buckets[exam_id] = []
                buckets[exam_id].append(v)
            return [(eid, buckets[eid]) for eid in ordered_ids]

        def _extract_row_series(self, col_name: str) -> Tuple[np.ndarray, np.ndarray]:
            ci = COL_INDEX.get(col_name, -1)
            if ci < 0:
                return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
            xs, ys = [], []
            for i, row in enumerate(self._data):
                try:
                    v = float(row[ci])
                    if np.isfinite(v):
                        xs.append(float(i + 1))
                        ys.append(v)
                except (ValueError, TypeError, IndexError):
                    pass
            return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

        def _compute_metric_shewhart(
            self, key: str
        ) -> Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]]:
            spec = METRIC_BY_KEY.get(key)
            groups = self._extract_exam_groups(key)
            use_log = self.log_cb.isChecked() and (spec.log_eligible if spec else True)
            ext = self._external_baselines.get(key)
            ext_tuple = None
            if ext is not None:
                ext_tuple = (ext[0], ext[1], ext[2])
                use_log = ext[3]
            exam_labels = [eid for eid, _ in groups]
            exam_means_raw = [float(np.mean(vals)) for _, vals in groups]
            summary = evaluate_shewhart_rules(
                labels=exam_labels,
                values=exam_means_raw,
                ref_count=self.ref_n_spin.value(),
                use_log=use_log,
                external_ref=ext_tuple,
            )
            return groups, summary, use_log, ext_tuple

        def _collect_plotted_series_for_scale_check(self, keys: List[str]) -> Dict[str, List[float]]:
            mode = self.mode_combo.currentIndex()
            out: Dict[str, List[float]] = {}
            for key in keys:
                if mode == 0:
                    _, summary, _, _ = self._compute_metric_shewhart(key)
                    vals = [p.value for p in summary.points if np.isfinite(p.value)]
                else:
                    _, y_arr = self._extract_row_series(key)
                    vals = [float(v) for v in y_arr if np.isfinite(v)]
                if vals:
                    out[key] = vals
            return out

        def _save_baseline_json(self):
            ref_n = self.ref_n_spin.value()
            use_log = self.log_cb.isChecked()
            payload: Dict[str, Any] = {
                "tool_version": TOOL_VERSION,
                "use_log": use_log,
                "ref_exams_requested": ref_n,
                "metrics": {},
            }
            for m in METRIC_CATALOG:
                groups = self._extract_exam_groups(m.key)
                if len(groups) < 2:
                    continue
                means = [float(np.mean(vals)) for _, vals in groups[:ref_n]]
                arr = safe_log_transform(means) if (use_log and m.log_eligible) else np.asarray(means, dtype=np.float64)
                arr = arr[np.isfinite(arr)]
                if arr.size >= 2:
                    payload["metrics"][m.key] = {
                        "mean": float(np.mean(arr)),
                        "sd": float(np.std(arr, ddof=1)),
                        "n": int(arr.size),
                        "use_log": bool(use_log and m.log_eligible),
                    }
            if not payload["metrics"]:
                QMessageBox.warning(
                    self, "Insufficient Data", "Need at least 2 exams with finite values to save a baseline."
                )
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Reference Baseline JSON", "qc_reference_baseline.json", "JSON Files (*.json)"
            )
            if not path:
                return
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                QMessageBox.information(
                    self, "Saved", f"Reference baseline saved for {len(payload['metrics'])} metrics."
                )
            except Exception as exc:
                QMessageBox.critical(self, "Save Error", str(exc))

        def _load_baseline_json(self):
            path, _ = QFileDialog.getOpenFileName(
                self, "Load Reference Baseline JSON", "", "JSON Files (*.json)"
            )
            if not path:
                return
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                loaded: Dict[str, Tuple[float, float, int, bool]] = {}
                for k, v in payload.get("metrics", {}).items():
                    loaded[k] = (float(v["mean"]), float(v["sd"]), int(v["n"]), bool(v.get("use_log", True)))
                self._external_baselines = loaded
                QMessageBox.information(self, "Loaded", f"Loaded locked baseline for {len(loaded)} metrics.")
                self.refresh()
            except Exception as exc:
                QMessageBox.critical(self, "Load Error", str(exc))

        def _clear_loaded_baseline(self):
            self._external_baselines.clear()
            self.refresh()

        def _populate_summary_table(
            self,
            keys: List[str],
            shewhart_cache: Dict[str, Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]]],
        ):
            rows_info: List[Tuple[float, str, str, str, str, str, str, str, str]] = []
            mode = self.mode_combo.currentIndex()
            min_pct = float(self.min_pct_spin.value())

            for key in keys:
                spec = METRIC_BY_KEY.get(key)
                prov = spec.provenance if spec else ""
                direction = spec.direction if spec else ""
                if mode == 0 and key in shewhart_cache:
                    _, summary, use_log, _ = shewhart_cache[key]
                    if np.isfinite(summary.ref_mean) and np.isfinite(summary.ref_sd):
                        if use_log:
                            raw_ref = back_transform_value(summary.ref_mean, True)
                            ref_str = (
                                f"ln: {summary.ref_mean:.4f} +/- {summary.ref_sd:.4f} "
                                f"(raw~{raw_ref:.4g}, n={summary.ref_n})"
                            )
                        else:
                            ref_str = f"{summary.ref_mean:.4f} +/- {summary.ref_sd:.4f} (n={summary.ref_n})"
                    else:
                        ref_str = "Need >=2 ref exams"
                    post = [p for p in summary.points if not p.is_reference]
                    post_z = [abs(p.z_score) for p in post if np.isfinite(p.z_score)]
                    peak_z = max(post_z) if post_z else float("nan")
                    peak_z_str = f"{peak_z:.2f} SD" if np.isfinite(peak_z) else "n/a"

                    pct_vals = [
                        compute_pct_delta_vs_ref(p.value, summary.ref_mean, use_log)
                        for p in post
                    ]
                    fin_pcts = [v for v in pct_vals if np.isfinite(v)]
                    if fin_pcts:
                        worst_pct = max(fin_pcts, key=lambda v: abs(v))
                        peak_pct_str = f"{worst_pct:+.2f}%"
                    else:
                        worst_pct = float("nan")
                        peak_pct_str = "n/a"

                    n_red = sum(1 for p in post if p.status == "RED")
                    n_amb = sum(1 for p in post if p.status == "AMBER")
                    n_grn = sum(1 for p in post if p.status == "GREEN")
                    rules = sorted({r for p in post for r in p.triggered_rules})
                    rule_txt = (" | Rules: " + ",".join(f"R{r}" for r in rules)) if rules else ""
                    low_caut = (
                        " [physically <" + f"{min_pct:g}%]"
                        if ((n_red > 0 or n_amb > 0) and np.isfinite(worst_pct) and abs(worst_pct) < min_pct)
                        else ""
                    )
                    if not post:
                        status_str = f"Ref only ({len(summary.points)} exam(s))"
                        tint = "none"
                    else:
                        status_str = f"RED={n_red}, AMB={n_amb}, GRN={n_grn}{rule_txt}{low_caut}"
                        tint = "red" if n_red > 0 else ("amber" if n_amb > 0 else "green")
                    sort_key = peak_z if np.isfinite(peak_z) else -1.0
                else:
                    _, y_arr = self._extract_row_series(key)
                    if y_arr.size > 0:
                        m_v = float(np.mean(y_arr))
                        sd_v = float(np.std(y_arr))
                        ref_str = f"mean={m_v:.4g}, SD={sd_v:.4g} (n={y_arr.size})"
                        peak_z = float(np.max(np.abs((y_arr - m_v) / sd_v))) if sd_v > 1e-12 else float("nan")
                        peak_z_str = f"{peak_z:.2f} SD (desc)" if np.isfinite(peak_z) else "n/a"
                        if abs(m_v) > 1e-12:
                            pcts = (y_arr - m_v) / abs(m_v) * 100.0
                            wp = float(pcts[int(np.argmax(np.abs(pcts)))])
                            peak_pct_str = f"{wp:+.2f}%"
                        else:
                            peak_pct_str = "n/a"
                        status_str = f"min={float(np.min(y_arr)):.4g}, max={float(np.max(y_arr)):.4g}"
                        sort_key = peak_z if np.isfinite(peak_z) else -1.0
                    else:
                        ref_str = "No finite data"
                        peak_z_str = "n/a"
                        peak_pct_str = "n/a"
                        status_str = "Empty"
                        sort_key = -1.0
                    tint = "none"

                rows_info.append(
                    (sort_key, key, prov, direction, ref_str, peak_z_str, peak_pct_str, status_str, tint)
                )

            # Sort descending by Peak Post-Ref |z| so the most responsive metrics appear first
            rows_info.sort(key=lambda t: t[0], reverse=True)

            self.summary_table.setRowCount(len(rows_info))
            tint_colors = {
                "red": QColor(253, 224, 224),
                "amber": QColor(255, 243, 214),
                "green": QColor(228, 247, 232),
            }
            for r_idx, (_, key, prov, direction, ref_str, peak_z_str, peak_pct_str, status_str, tint) in enumerate(rows_info):
                vals = [key, prov, direction, ref_str, peak_z_str, peak_pct_str, status_str]
                for c_idx, txt in enumerate(vals):
                    cell = QTableWidgetItem(txt)
                    if tint in tint_colors and c_idx in (4, 5, 6):
                        cell.setBackground(tint_colors[tint])
                    self.summary_table.setItem(r_idx, c_idx, cell)

        def _extract_all_exam_raw_means(self) -> Dict[str, Dict[str, float]]:
            """Compute per-exam mean across ALL recorded metrics for physical-signature diagnosis."""
            ei = COL_INDEX["ExamID"]
            buckets: Dict[str, Dict[str, List[float]]] = {}
            for i, row in enumerate(self._data):
                eid = row[ei] if ei < len(row) and row[ei] else f"Row_{i+1}"
                if eid not in buckets:
                    buckets[eid] = {}
                for k in METRIC_KEYS:
                    ci = COL_INDEX[k]
                    if ci >= len(row):
                        continue
                    try:
                        v = float(row[ci])
                        if np.isfinite(v):
                            buckets[eid].setdefault(k, []).append(v)
                    except (ValueError, TypeError):
                        pass
            return {
                eid: {k: float(np.mean(vs)) for k, vs in mdict.items() if vs}
                for eid, mdict in buckets.items()
            }

        def _populate_traffic_light_matrix(
            self,
            keys: List[str],
            shewhart_cache: Dict[str, Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]]],
        ):
            """Populate White et al. Fig. 6 style Exam x Metric traffic-light scorecard."""
            all_exams = self._unified_exam_order(keys, shewhart_cache)
            exam_raw_all = self._extract_all_exam_raw_means()
            min_pct = float(self.min_pct_spin.value())

            headers = ["Exam ID", "Overall Verdict", "Physical Signature"] + list(keys)
            self.traffic_table.setColumnCount(len(headers))
            self.traffic_table.setHorizontalHeaderLabels(headers)
            self.traffic_table.setRowCount(len(all_exams))

            # Build per-metric lookup: exam_id -> ShewhartPointResult
            point_lookup: Dict[str, Dict[str, ShewhartPointResult]] = {}
            ref_info: Dict[str, Tuple[float, bool]] = {}
            for k in keys:
                if k not in shewhart_cache:
                    continue
                _, summary, use_log, _ = shewhart_cache[k]
                point_lookup[k] = {pt.label: pt for pt in summary.points}
                ref_info[k] = (summary.ref_mean, use_log)

            status_bg = {
                "REF": QColor(220, 235, 250),
                "GREEN": QColor(224, 245, 229),
                "AMBER": QColor(255, 241, 206),
                "RED": QColor(253, 218, 218),
                "N/A": QColor(240, 240, 240),
            }

            n_ref_ex = n_grn_ex = n_amb_ex = n_red_ex = n_low_caut = 0

            for r_idx, eid in enumerate(all_exams):
                pt_for_exam: Dict[str, ShewhartPointResult] = {}
                for k in keys:
                    pt = point_lookup.get(k, {}).get(eid)
                    if pt is not None:
                        pt_for_exam[k] = pt

                ex_sum = summarize_exam_traffic_light(
                    exam_id=eid,
                    point_by_metric=pt_for_exam,
                    ref_info_by_metric=ref_info,
                    exam_raw_means=exam_raw_all.get(eid),
                    min_practical_pct=min_pct,
                )
                if ex_sum.overall_status == "REF":
                    n_ref_ex += 1
                elif ex_sum.overall_status == "GREEN":
                    n_grn_ex += 1
                elif ex_sum.overall_status == "AMBER":
                    n_amb_ex += 1
                elif ex_sum.overall_status == "RED":
                    n_red_ex += 1
                if ex_sum.low_effect_caution:
                    n_low_caut += 1

                c_eid = QTableWidgetItem(eid)
                c_ver = QTableWidgetItem(ex_sum.verdict_text)
                if ex_sum.overall_status in status_bg:
                    c_ver.setBackground(status_bg[ex_sum.overall_status])
                c_sig = QTableWidgetItem(ex_sum.signature_text or "-")
                if eid in exam_raw_all:
                    diag = diagnose_pair_metrics(exam_raw_all[eid])
                    c_sig.setToolTip(diag.details)

                self.traffic_table.setItem(r_idx, 0, c_eid)
                self.traffic_table.setItem(r_idx, 1, c_ver)
                self.traffic_table.setItem(r_idx, 2, c_sig)

                for m_idx, k in enumerate(keys):
                    pt = pt_for_exam.get(k)
                    if pt is None:
                        cell = QTableWidgetItem("N/A")
                        cell.setBackground(status_bg["N/A"])
                        self.traffic_table.setItem(r_idx, 3 + m_idx, cell)
                        continue

                    ref_mean, use_log = ref_info.get(k, (float("nan"), False))
                    pct = compute_pct_delta_vs_ref(pt.value, ref_mean, use_log)
                    raw_val = back_transform_value(pt.value, use_log)

                    if pt.status == "REF":
                        txt = f"REF ({raw_val:.4g})" if np.isfinite(raw_val) else "REF"
                    elif pt.status == "N/A":
                        txt = f"{raw_val:.4g}" if np.isfinite(raw_val) else "N/A"
                    else:
                        z_txt = f"{pt.z_score:+.1f} SD" if np.isfinite(pt.z_score) else "n/a"
                        p_txt = f" ({pct:+.1f}%)" if np.isfinite(pct) else ""
                        r_txt = (" [" + ",".join(f"R{r}" for r in pt.triggered_rules) + "]") if pt.triggered_rules else ""
                        txt = f"{z_txt}{p_txt}{r_txt}"

                    cell = QTableWidgetItem(txt)
                    if pt.status in status_bg:
                        cell.setBackground(status_bg[pt.status])

                    tip_lines = [
                        f"Exam: {eid} | Metric: {k}",
                        f"Status: {pt.status}",
                        f"Physical value: {raw_val:.5g}" if np.isfinite(raw_val) else "Physical value: n/a",
                    ]
                    if use_log and np.isfinite(pt.value):
                        tip_lines.append(f"ln(IQM) value: {pt.value:.5f}")
                    if np.isfinite(pt.z_score):
                        tip_lines.append(f"z-score: {pt.z_score:+.3f} SD")
                    if np.isfinite(pct):
                        tip_lines.append(f"Physical change vs ref: {pct:+.2f}%")
                    if pt.triggered_rules:
                        tip_lines.append("Triggered rules:")
                        for r in pt.triggered_rules:
                            tip_lines.append("  - " + SHEWHART_RULE_DESCRIPTIONS.get(r, f"Rule {r}"))
                    cell.setToolTip("\n".join(tip_lines))
                    self.traffic_table.setItem(r_idx, 3 + m_idx, cell)

            caut_str = f" | Low-effect caution (<{min_pct:g}%): {n_low_caut}" if n_low_caut else ""
            self.tl_summary_lbl.setText(
                f"Traffic-Light Scorecard ({len(all_exams)} exams x {len(keys)} checked metrics): "
                f"REF={n_ref_ex}, GREEN={n_grn_ex}, AMBER={n_amb_ex}, RED={n_red_ex}{caut_str}"
            )

        def _export_traffic_light_csv(self):
            rows = self.traffic_table.rowCount()
            cols = self.traffic_table.columnCount()
            if rows == 0 or cols == 0:
                QMessageBox.information(self, "Empty Matrix", "No exams recorded to export yet.")
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Traffic-Light Scorecard CSV", "qc_traffic_light_scorecard.csv", "CSV Files (*.csv)"
            )
            if not path:
                return
            try:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    hdrs = [
                        self.traffic_table.horizontalHeaderItem(c).text()
                        if self.traffic_table.horizontalHeaderItem(c) is not None
                        else f"Col_{c}"
                        for c in range(cols)
                    ]
                    writer.writerow(hdrs)
                    for r in range(rows):
                        writer.writerow([
                            self.traffic_table.item(r, c).text() if self.traffic_table.item(r, c) is not None else ""
                            for c in range(cols)
                        ])
                QMessageBox.information(self, "Exported", f"Traffic-light matrix exported to:\n{path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))

        def _add_scatter_with_tips(self, pw: Any, spots: List[Dict[str, Any]]):
            """Attach scatter points with rich hover tooltips, falling back gracefully on older pyqtgraph."""
            try:
                item = pg.ScatterPlotItem(
                    spots=spots,
                    hoverable=True,
                    tip=lambda _x, _y, data: str(data) if data else "",
                )
            except TypeError:
                clean_spots = [{k: v for k, v in s.items() if k != "data"} for s in spots]
                item = pg.ScatterPlotItem(spots=clean_spots)
            pw.addItem(item)

        def _unified_exam_order(
            self,
            keys: List[str],
            shewhart_cache: Dict[str, Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]]],
        ) -> List[str]:
            seen: Dict[str, bool] = {}
            ordered: List[str] = []
            for key in keys:
                if key not in shewhart_cache:
                    continue
                groups = shewhart_cache[key][0]
                for eid, _ in groups:
                    if eid not in seen:
                        seen[eid] = True
                        ordered.append(eid)
            return ordered

        def refresh(self, *_args):
            self._update_option_enabled_states()
            self.quick_z_btn.setVisible(False)
            self.quick_stack_btn.setVisible(False)
            self._clear_plots()

            selected = self._selected_metric_keys()
            if not selected:
                self._set_banner_style("info")
                self.status_lbl.setText("Check one or more metrics on the left to plot.")
                self.summary_table.setRowCount(0)
                self.traffic_table.setRowCount(0)
                return

            mode = self.mode_combo.currentIndex()
            layout_mode = self.layout_combo.currentIndex()

            # Always compute Shewhart summaries so the Traffic-Light Matrix tab stays live in every mode
            shewhart_cache: Dict[
                str,
                Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]],
            ] = {}
            for key in selected:
                shewhart_cache[key] = self._compute_metric_shewhart(key)

            self._populate_summary_table(selected, shewhart_cache)
            self._populate_traffic_light_matrix(selected, shewhart_cache)

            if layout_mode == 0:
                self._render_stacked(selected, mode, shewhart_cache)
            elif layout_mode == 1:
                self._render_zscore_overlay(selected, mode, shewhart_cache)
            else:
                self._render_raw_overlay(selected, mode, shewhart_cache)

        def _draw_single_shewhart_into(
            self,
            pw: Any,
            y_name: str,
            groups: List[Tuple[str, List[float]]],
            summary: ShewhartSummary,
            use_log: bool,
            ext_tuple: Optional[Tuple[float, float, int]],
            exam_to_x: Optional[Dict[str, float]] = None,
            all_exam_labels: Optional[List[str]] = None,
            show_bottom_label: bool = True,
        ):
            if not groups:
                pw.setTitle(f"{y_name} — no finite data yet")
                return

            if exam_to_x is None:
                xs = np.arange(len(groups), dtype=np.float64)
                tick_labels = [eid for eid, _ in groups]
            else:
                xs = np.array([exam_to_x[eid] for eid, _ in groups], dtype=np.float64)
                tick_labels = all_exam_labels or [eid for eid, _ in groups]

            y_vals = np.array([p.value for p in summary.points], dtype=np.float64)

            if self.boxplot_cb.isChecked():
                box_w = 0.26
                for idx, (_, slice_vals) in enumerate(groups):
                    x_pos = float(xs[idx])
                    arr = safe_log_transform(slice_vals) if use_log else np.asarray(slice_vals, dtype=np.float64)
                    arr = arr[np.isfinite(arr)]
                    if arr.size < 2:
                        continue
                    q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
                    lo, hi = float(np.min(arr)), float(np.max(arr))
                    pw.plot([x_pos, x_pos], [lo, hi], pen=pg.mkPen(color=(120, 120, 120), width=1))
                    pw.plot(
                        [x_pos - box_w, x_pos + box_w, x_pos + box_w, x_pos - box_w, x_pos - box_w],
                        [q1, q1, q3, q3, q1],
                        pen=pg.mkPen(color=(90, 100, 115), width=1),
                    )
                    pw.plot(
                        [x_pos - box_w, x_pos + box_w], [med, med],
                        pen=pg.mkPen(color=(60, 60, 60), width=1.5),
                    )

            status_brush = {
                "REF": pg.mkBrush(70, 130, 180, 230),
                "GREEN": pg.mkBrush(34, 153, 84, 235),
                "AMBER": pg.mkBrush(230, 145, 0, 240),
                "RED": pg.mkBrush(205, 45, 45, 245),
                "N/A": pg.mkBrush(140, 140, 140, 200),
            }
            valid_idx = np.isfinite(y_vals)
            if np.any(valid_idx):
                pw.plot(xs[valid_idx], y_vals[valid_idx], pen=pg.mkPen(color=(150, 165, 180), width=1.2))
                spots = []
                for idx, pt in enumerate(summary.points):
                    if np.isfinite(pt.value):
                        raw_v = back_transform_value(pt.value, use_log)
                        pct_v = compute_pct_delta_vs_ref(pt.value, summary.ref_mean, use_log)
                        tip_parts = [
                            f"{pt.label} | {y_name} [{pt.status}]",
                            f"Raw={raw_v:.5g}" + (f" | ln={pt.value:.4f}" if use_log else ""),
                        ]
                        if np.isfinite(pt.z_score):
                            tip_parts.append(
                                f"z={pt.z_score:+.2f} SD"
                                + (f" ({pct_v:+.2f}% vs ref)" if np.isfinite(pct_v) else "")
                            )
                        for r in pt.triggered_rules:
                            tip_parts.append(SHEWHART_RULE_DESCRIPTIONS.get(r, f"Rule {r}"))
                        spots.append({
                            "pos": (float(xs[idx]), pt.value),
                            "brush": status_brush.get(pt.status, status_brush["N/A"]),
                            "pen": pg.mkPen("k", width=0.8),
                            "size": 10 if pt.status in ("AMBER", "RED") else 8,
                            "data": "\n".join(tip_parts),
                        })
                self._add_scatter_with_tips(pw, spots)

            if np.isfinite(summary.ref_mean) and np.isfinite(summary.ref_sd) and summary.ref_sd > 0:
                pw.addLine(y=summary.ref_mean, pen=pg.mkPen(color=(30, 30, 30), width=1.6))
                for mult, col, style in (
                    (2.0, (215, 125, 0), Qt.DashLine),
                    (3.0, (195, 35, 35), Qt.DotLine),
                ):
                    pw.addLine(
                        y=summary.ref_mean + mult * summary.ref_sd,
                        pen=pg.mkPen(color=col, width=1.2, style=style),
                    )
                    pw.addLine(
                        y=summary.ref_mean - mult * summary.ref_sd,
                        pen=pg.mkPen(color=col, width=1.2, style=style),
                    )

            if ext_tuple is None and 0 < self.ref_n_spin.value() < len(tick_labels):
                pw.addLine(x=self.ref_n_spin.value() - 0.5, pen=pg.mkPen(color=(40, 40, 40), width=1.8))

            axis_b = pw.getAxis("bottom")
            axis_b.setTicks([[(i, lbl[:16]) for i, lbl in enumerate(tick_labels)]])
            y_label = f"ln({y_name})" if use_log else y_name
            spec = METRIC_BY_KEY.get(y_name)
            prov = spec.provenance if spec else ""
            pw.setTitle(f"{y_label}  [{prov}]", size="10pt")
            pw.setLabel("left", y_label)
            if show_bottom_label:
                pw.setLabel("bottom", "Exam ID (vertical bar = Reference | Constancy/Test)")

        def _render_stacked(
            self,
            keys: List[str],
            mode: int,
            shewhart_cache: Dict[str, Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]]],
        ):
            all_exams = self._unified_exam_order(keys, shewhart_cache) if mode == 0 else []
            exam_to_x = {eid: float(i) for i, eid in enumerate(all_exams)}

            sub_h = 340 if len(keys) == 1 else (230 if len(keys) <= 3 else 195)
            first_pw = None
            plotted_n = 0

            for idx, key in enumerate(keys):
                pw = self._new_plot_widget(min_height=sub_h)
                if first_pw is None:
                    first_pw = pw
                else:
                    pw.setXLink(first_pw)

                is_last = idx == len(keys) - 1
                if mode == 0:
                    groups, summary, use_log, ext_tuple = shewhart_cache[key]
                    if groups:
                        plotted_n += 1
                    self._draw_single_shewhart_into(
                        pw, key, groups, summary, use_log, ext_tuple,
                        exam_to_x=exam_to_x if all_exams else None,
                        all_exam_labels=all_exams if all_exams else None,
                        show_bottom_label=is_last,
                    )
                else:
                    xs, ys = self._extract_row_series(key)
                    if ys.size == 0:
                        pw.setTitle(f"{key} — no finite values")
                        continue
                    plotted_n += 1
                    col = self._SERIES_COLORS[idx % len(self._SERIES_COLORS)]
                    pw.plot(xs, ys, pen=pg.mkPen(col, width=2))
                    pw.addItem(pg.ScatterPlotItem(x=xs, y=ys, size=7, brush=pg.mkBrush(*col, 220)))
                    if mode == 2:
                        mean_y = float(np.mean(ys))
                        pw.addLine(y=mean_y, pen=pg.mkPen((80, 80, 80), style=Qt.DashLine))
                        for pct, c_band in ((5.0, (220, 140, 0)), (10.0, (200, 40, 40))):
                            d = abs(mean_y) * pct / 100.0
                            pw.addLine(y=mean_y + d, pen=pg.mkPen(c_band, style=Qt.DotLine))
                            pw.addLine(y=mean_y - d, pen=pg.mkPen(c_band, style=Qt.DotLine))
                    spec = METRIC_BY_KEY.get(key)
                    pw.setTitle(f"{key}  [{spec.provenance if spec else ''}]", size="10pt")
                    pw.setLabel("left", key)
                    if is_last:
                        pw.setLabel("bottom", "Measurement Row")

            self._set_banner_style("pass" if plotted_n > 0 else "info")
            if mode == 0:
                self.status_lbl.setText(
                    f"Stacked Subplots (White et al. Fig. 3-4 style): {plotted_n}/{len(keys)} metrics plotted "
                    "with synchronised X-axis & independent native/ln Y-axes (no scale distortion)."
                )
            elif mode == 2:
                self.status_lbl.setText(
                    f"Stacked Legacy +/-5% / +/-10% Charts ({plotted_n} metrics). "
                    "Note: descriptive mean drifts as rows are added; use Shewhart mode for fixed-baseline QC."
                )
            else:
                self.status_lbl.setText(f"Stacked Running Charts ({plotted_n} metrics, synchronised X-axis).")
            self.setWindowTitle(f"Stacked Multi-Metric Charts ({len(keys)} metrics)")

        def _render_zscore_overlay(
            self,
            keys: List[str],
            mode: int,
            shewhart_cache: Dict[str, Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]]],
        ):
            pw = self._new_plot_widget(min_height=340)
            pw.addLegend(offset=(10, 10))
            use_abs = self.abs_z_cb.isChecked()
            plotted: List[str] = []
            skipped: List[str] = []

            if mode == 0:
                all_exams = self._unified_exam_order(keys, shewhart_cache)
                exam_to_x = {eid: float(i) for i, eid in enumerate(all_exams)}

                # Reference control lines in standardised sigma_ref units
                pw.addLine(y=0.0, pen=pg.mkPen((30, 30, 30), width=1.6))
                for mult, col, style in (
                    (1.0, (150, 150, 150), Qt.DashLine),
                    (2.0, (215, 125, 0), Qt.DashLine),
                    (3.0, (195, 35, 35), Qt.DotLine),
                ):
                    pw.addLine(y=mult, pen=pg.mkPen(col, width=1.2, style=style))
                    if not use_abs:
                        pw.addLine(y=-mult, pen=pg.mkPen(col, width=1.2, style=style))

                if 0 < self.ref_n_spin.value() < len(all_exams) and not any(
                    k in self._external_baselines for k in keys
                ):
                    pw.addLine(x=self.ref_n_spin.value() - 0.5, pen=pg.mkPen((40, 40, 40), width=1.8))

                for idx, key in enumerate(keys):
                    groups, summary, _, _ = shewhart_cache[key]
                    xs_list, zs_list = [], []
                    for pt in summary.points:
                        if np.isfinite(pt.z_score) and pt.label in exam_to_x:
                            xs_list.append(exam_to_x[pt.label])
                            zs_list.append(abs(pt.z_score) if use_abs else pt.z_score)
                    if not zs_list:
                        skipped.append(key)
                        continue
                    plotted.append(key)
                    col = self._SERIES_COLORS[idx % len(self._SERIES_COLORS)]
                    sym = self._SERIES_SYMBOLS[idx % len(self._SERIES_SYMBOLS)]
                    pw.plot(
                        np.asarray(xs_list, dtype=np.float64),
                        np.asarray(zs_list, dtype=np.float64),
                        pen=pg.mkPen(col, width=2),
                        symbol=sym,
                        symbolSize=8,
                        symbolBrush=pg.mkBrush(*col, 225),
                        symbolPen=pg.mkPen("k", width=0.6),
                        name=key,
                    )

                axis_b = pw.getAxis("bottom")
                axis_b.setTicks([[(i, lbl[:16]) for i, lbl in enumerate(all_exams)]])
                pw.setLabel("left", "|z| = |y - mu_ref| / SD_ref" if use_abs else "Standardised z = (y - mu_ref) / SD_ref")
                pw.setLabel("bottom", "Exam ID (vertical bar = Reference | Constancy/Test)")
            else:
                pw.addLine(y=0.0, pen=pg.mkPen((30, 30, 30), width=1.5))
                for mult, col, style in ((2.0, (215, 125, 0), Qt.DashLine), (3.0, (195, 35, 35), Qt.DotLine)):
                    pw.addLine(y=mult, pen=pg.mkPen(col, width=1.1, style=style))
                    if not use_abs:
                        pw.addLine(y=-mult, pen=pg.mkPen(col, width=1.1, style=style))

                for idx, key in enumerate(keys):
                    xs, ys = self._extract_row_series(key)
                    if ys.size < 2:
                        skipped.append(key)
                        continue
                    sd_v = float(np.std(ys, ddof=1))
                    if not np.isfinite(sd_v) or sd_v <= 1e-12:
                        skipped.append(key)
                        continue
                    zs = (ys - float(np.mean(ys))) / sd_v
                    if use_abs:
                        zs = np.abs(zs)
                    plotted.append(key)
                    col = self._SERIES_COLORS[idx % len(self._SERIES_COLORS)]
                    sym = self._SERIES_SYMBOLS[idx % len(self._SERIES_SYMBOLS)]
                    pw.plot(
                        xs, zs,
                        pen=pg.mkPen(col, width=2),
                        symbol=sym,
                        symbolSize=7,
                        symbolBrush=pg.mkBrush(*col, 225),
                        symbolPen=pg.mkPen("k", width=0.6),
                        name=key,
                    )
                pw.setLabel("left", "Descriptive |z|" if use_abs else "Descriptive z = (y - mean) / SD")
                pw.setLabel("bottom", "Measurement Row")

            # Check polarity caveat if signed z-scores mix opposite-direction metrics
            pols = {_direction_polarity(METRIC_BY_KEY.get(k)) for k in plotted}
            mixed_dir = ("higher" in pols) and ("lower" in pols)

            if not plotted:
                self._set_banner_style("warn")
                self.status_lbl.setText(
                    "Cannot compute standardised z-scores yet: need >=2 reference exams with non-zero variance "
                    f"(skipped: {', '.join(skipped)})."
                )
            elif mixed_dir and not use_abs:
                self._set_banner_style("warn")
                skip_txt = f" | Skipped (zero ref SD): {', '.join(skipped)}" if skipped else ""
                self.status_lbl.setText(
                    f"Z-Score Overlay ({len(plotted)} metrics in dimensionless SD units) — fair scale comparison. "
                    "Note: higher=closer and lower=closer metrics move in opposite signs; tick 'Plot |z|' to compare "
                    f"pure effect size.{skip_txt}"
                )
            else:
                self._set_banner_style("pass")
                skip_txt = f" | Skipped (zero ref SD): {', '.join(skipped)}" if skipped else ""
                mode_note = "locked reference SD" if mode == 0 else "descriptive full-series SD"
                self.status_lbl.setText(
                    f"Z-Score Overlay ({len(plotted)} metrics, {mode_note}) — all metrics fairly scaled in SD units.{skip_txt}"
                )
            self.setWindowTitle(f"Standardised Z-Score Overlay ({len(plotted)} metrics)")

        def _render_raw_overlay(
            self,
            keys: List[str],
            mode: int,
            shewhart_cache: Dict[str, Tuple[List[Tuple[str, List[float]]], ShewhartSummary, bool, Optional[Tuple[float, float, int]]]],
        ):
            series_map = self._collect_plotted_series_for_scale_check(keys)
            check = check_scale_compatibility(series_map, specs=METRIC_BY_KEY)

            if not check.compatible and not self.override_scale_cb.isChecked():
                self._set_banner_style("fail")
                details = " | ".join(check.warnings)
                self.status_lbl.setText(
                    f"{check.summary} {details} "
                    "(Or tick 'Override scale check' / click 'Filter Scale-Compatible Only'.)"
                )
                self.quick_z_btn.setVisible(True)
                self.quick_stack_btn.setVisible(True)
                self.setWindowTitle("Raw Overlay Blocked — Scale Mismatch Detected")
                return

            pw = self._new_plot_widget(min_height=340)
            pw.addLegend(offset=(10, 10))
            plotted = 0

            if mode == 0:
                all_exams = self._unified_exam_order(keys, shewhart_cache)
                exam_to_x = {eid: float(i) for i, eid in enumerate(all_exams)}
                if 0 < self.ref_n_spin.value() < len(all_exams) and not any(
                    k in self._external_baselines for k in keys
                ):
                    pw.addLine(x=self.ref_n_spin.value() - 0.5, pen=pg.mkPen((40, 40, 40), width=1.8))

                for idx, key in enumerate(keys):
                    _, summary, use_log, _ = shewhart_cache[key]
                    xs_list, ys_list = [], []
                    for pt in summary.points:
                        if np.isfinite(pt.value) and pt.label in exam_to_x:
                            xs_list.append(exam_to_x[pt.label])
                            ys_list.append(pt.value)
                    if not ys_list:
                        continue
                    plotted += 1
                    col = self._SERIES_COLORS[idx % len(self._SERIES_COLORS)]
                    sym = self._SERIES_SYMBOLS[idx % len(self._SERIES_SYMBOLS)]
                    lbl = f"ln({key})" if use_log else key
                    pw.plot(
                        np.asarray(xs_list, dtype=np.float64),
                        np.asarray(ys_list, dtype=np.float64),
                        pen=pg.mkPen(col, width=2),
                        symbol=sym,
                        symbolSize=8,
                        symbolBrush=pg.mkBrush(*col, 225),
                        symbolPen=pg.mkPen("k", width=0.6),
                        name=lbl,
                    )
                    if np.isfinite(summary.ref_mean):
                        pw.addLine(y=summary.ref_mean, pen=pg.mkPen((*col, 130), width=1.0, style=Qt.DotLine))
                axis_b = pw.getAxis("bottom")
                axis_b.setTicks([[(i, lbl[:16]) for i, lbl in enumerate(all_exams)]])
                pw.setLabel("left", "Shared Metric Value (raw / ln)")
                pw.setLabel("bottom", "Exam ID (vertical bar = Reference | Constancy/Test)")
            else:
                for idx, key in enumerate(keys):
                    xs, ys = self._extract_row_series(key)
                    if ys.size == 0:
                        continue
                    plotted += 1
                    col = self._SERIES_COLORS[idx % len(self._SERIES_COLORS)]
                    sym = self._SERIES_SYMBOLS[idx % len(self._SERIES_SYMBOLS)]
                    pw.plot(
                        xs, ys,
                        pen=pg.mkPen(col, width=2),
                        symbol=sym,
                        symbolSize=7,
                        symbolBrush=pg.mkBrush(*col, 225),
                        symbolPen=pg.mkPen("k", width=0.6),
                        name=key,
                    )
                pw.setLabel("left", "Shared Metric Value")
                pw.setLabel("bottom", "Measurement Row")

            if not check.compatible:
                self._set_banner_style("warn")
                self.status_lbl.setText(
                    f"OVERRIDE ACTIVE — {check.summary} {' | '.join(check.warnings)}"
                )
            elif check.warnings:
                self._set_banner_style("warn")
                self.status_lbl.setText(f"{check.summary} {' | '.join(check.warnings)}")
            else:
                self._set_banner_style("pass")
                self.status_lbl.setText(f"{check.summary} ({plotted} metrics overlaid on shared Y-axis.)")
            self.setWindowTitle(f"Raw / ln Overlay ({plotted} metrics)")


    class ImageComparisonTool(QMainWindow):
        """Main GUI combining White et al. (2025) QC workflow with Stage 1-2 multi-format hardening."""

        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"Image Series Comparison & AI-QC Tool ({TOOL_VERSION})")
            self.resize(1320, 860)

            self.series1_paths: List[str] = []
            self.series2_paths: List[str] = []
            self.series_label1 = ""
            self.series_label2 = ""
            self.current_slice1 = 0
            self.current_slice2 = 0
            self.current_img1: Optional[LoadedImage] = None
            self.current_img2: Optional[LoadedImage] = None

            self._reg_cache: Dict[tuple, Tuple[np.ndarray, np.ndarray, str]] = {}
            self.measurements: List[List[str]] = []

            self.roi_signal: Optional[pg.RectROI] = None
            self.roi_noise: Optional[pg.RectROI] = None
            self.roi_signal_mirror: Optional[pg.RectROI] = None
            self.roi_noise_mirror: Optional[pg.RectROI] = None
            self.central_box1: Optional[pg.RectROI] = None
            self.central_box2: Optional[pg.RectROI] = None

            self.ssim_window = None
            self.diff_window = None
            self.reldiff_window = None
            self.chart_window: Optional[ChartWindow] = None
            self.measurements_window = None
            self._table_widget: Optional[QTableWidget] = None

            self._init_ui()

        def _init_ui(self):
            central = QWidget()
            self.setCentralWidget(central)
            main = QVBoxLayout()

            # Top domain banners above each viewer
            banner_row = QHBoxLayout()
            self.banner1 = QLabel("Series 1 (Reference): Not loaded")
            self.banner2 = QLabel("Series 2 (Test / AI / Current): Not loaded")
            for b in (self.banner1, self.banner2):
                b.setStyleSheet(
                    "padding: 5px 8px; background: #eef3f8; border: 1px solid #c5d2e0; font-weight: bold;"
                )
                banner_row.addWidget(b)
            main.addLayout(banner_row)

            # Side-by-side image viewers
            view_row = QHBoxLayout()
            self.view1 = pg.ImageView()
            self.view2 = pg.ImageView()
            view_row.addWidget(self.view1)
            view_row.addWidget(self.view2)
            main.addLayout(view_row, stretch=1)

            # Slice sliders
            s1_row = QHBoxLayout()
            self.s1_lbl = QLabel("Ref slice: 0/0")
            self.slider1 = QSlider(Qt.Horizontal)
            self.slider1.valueChanged.connect(self._on_slider1)
            s1_row.addWidget(self.s1_lbl)
            s1_row.addWidget(self.slider1)
            main.addLayout(s1_row)

            s2_row = QHBoxLayout()
            self.s2_lbl = QLabel("Test slice: 0/0")
            self.slider2 = QSlider(Qt.Horizontal)
            self.slider2.valueChanged.connect(self._on_slider2)
            s2_row.addWidget(self.s2_lbl)
            s2_row.addWidget(self.slider2)
            main.addLayout(s2_row)

            # Primary actions row
            act_row = QHBoxLayout()
            btn_load1 = QPushButton("Load Series 1 (Ref)")
            btn_load1.clicked.connect(lambda: self.load_series(1))
            btn_load2 = QPushButton("Load Series 2 (Test)")
            btn_load2.clicked.connect(lambda: self.load_series(2))
            btn_analyze = QPushButton("Analyze Slice [Enter]")
            btn_analyze.clicked.connect(self.analyze_current_slice)
            btn_batch = QPushButton("Analyze Entire Series (Batch)")
            btn_batch.setToolTip("White et al. (2025) workflow: run every matched slice and group under one ExamID.")
            btn_batch.clicked.connect(self.analyze_entire_series)
            btn_chart = QPushButton("Control Charts & Traffic-Light")
            btn_chart.clicked.connect(self._open_chart)
            btn_guide = QPushButton("Metric Guide")
            btn_guide.clicked.connect(lambda: MetricGuideDialog(self).exec_())
            btn_quick = QPushButton("Quick Guide")
            btn_quick.clicked.connect(lambda: QuickGuideDialog(self).exec_())
            btn_diag = QPushButton("Diagnostics")
            btn_diag.clicked.connect(
                lambda: DiagnosticsDialog(self.current_img1, self.current_img2, self).exec_()
            )
            for w in (btn_load1, btn_load2, btn_analyze, btn_batch, btn_chart, btn_guide, btn_quick, btn_diag):
                act_row.addWidget(w)
            main.addLayout(act_row)

            # Analysis & White et al. options panel
            opt_group = QGroupBox("Analysis Domain, ROI Mode & Alignment Options")
            opt_v = QVBoxLayout()

            row_a = QHBoxLayout()
            row_a.addWidget(QLabel("Evaluation Region:"))
            self.roi_mode_combo = QComboBox()
            self.roi_mode_combo.addItems([
                "Central 1/3 ROI (White et al. 2025)",
                "Manual Signal ROI (Blue Box)",
                "Full Image (Valid Overlap)",
            ])
            self.roi_mode_combo.currentIndexChanged.connect(self._update_central_box_overlay)
            row_a.addWidget(self.roi_mode_combo)

            row_a.addWidget(QLabel("Locked Comparison Range (R):"))
            self.range_spin = QDoubleSpinBox()
            self.range_spin.setDecimals(2)
            self.range_spin.setRange(0.01, 1e9)
            self.range_spin.setValue(4095.0)
            self.range_spin.setToolTip(
                "Fixed intensity span R for SSIM, pSNR_FixedRange, VIF_Approx, and Tenengrad.\n"
                "Keep constant across an entire QC cohort (e.g. 4095 for 12-bit MR, 255 for 8-bit PNG)."
            )
            row_a.addWidget(self.range_spin)

            self.apply_lut_cb = QCheckBox("DICOM Modality LUT / Rescale")
            self.apply_lut_cb.setChecked(True)
            self.apply_lut_cb.setToolTip(
                "Apply pydicom apply_modality_lut() (RescaleSlope/Intercept) before analysis."
            )
            self.apply_lut_cb.toggled.connect(self._on_modality_toggle)
            row_a.addWidget(self.apply_lut_cb)

            self.fixed_hist_cb = QCheckBox("Fixed-range histograms")
            self.fixed_hist_cb.setChecked(False)
            self.fixed_hist_cb.setToolTip(
                "Unchecked = shared pair [min, max] (White et al. / v4); Checked = fixed [0, R] bounds."
            )
            row_a.addWidget(self.fixed_hist_cb)
            row_a.addStretch()
            opt_v.addLayout(row_a)

            row_b = QHBoxLayout()
            self.reg_cb = QCheckBox("Rigid registration (SimpleITK)")
            self.reg_cb.setEnabled(HAVE_SITK)
            if not HAVE_SITK:
                self.reg_cb.setToolTip("Install SimpleITK (pip install SimpleITK) to enable.")
            row_b.addWidget(self.reg_cb)

            self.show_aligned_cb = QCheckBox("Show aligned Series 2 in viewer")
            self.show_aligned_cb.setChecked(True)
            row_b.addWidget(self.show_aligned_cb)

            self.show_ssim_cb = QCheckBox("SSIM map")
            self.show_reldiff_cb = QCheckBox("Relative diff % map (Fig. 5)")
            self.show_diff_cb = QCheckBox("Signed diff map")
            for w in (self.show_ssim_cb, self.show_reldiff_cb, self.show_diff_cb):
                row_b.addWidget(w)
            row_b.addStretch()
            opt_v.addLayout(row_b)

            opt_group.setLayout(opt_v)
            main.addWidget(opt_group)

            # Live Physical-Signature Diagnosis banner
            self.diagnosis_lbl = QLabel(
                "Diagnosis: Load Series 1 (Ref) and Series 2 (Test), then click Analyze Slice or Batch."
            )
            self.diagnosis_lbl.setWordWrap(True)
            self.diagnosis_lbl.setStyleSheet(
                "padding: 5px 8px; background: #f3f5f8; border: 1px solid #d0d7de; font-size: 11px; color: #333;"
            )
            main.addWidget(self.diagnosis_lbl)

            # Footer status bar
            self.status_bar = QLabel(
                f"Ready | SimpleITK: {'OK' if HAVE_SITK else 'missing'} | "
                f"BRISQUE: {'OK' if HAVE_BRISQUE else 'optional (missing)'} | "
                f"skimage: {'OK' if HAVE_SKIMAGE else 'SciPy fallback'} | "
                f"tifffile: {'OK' if HAVE_TIFFFILE else 'Pillow fallback'}"
            )
            self.status_bar.setStyleSheet("color: #444; font-size: 11px;")
            main.addWidget(self.status_bar)

            central.setLayout(main)
            self._init_rois()
            self.installEventFilter(self)

        # ── ROIs ──────────────────────────────────────────────────────────────

        def _init_rois(self):
            self.roi_signal = pg.RectROI([20, 20], [40, 40], pen=pg.mkPen("b", width=2))
            self.roi_noise = pg.RectROI([70, 20], [40, 40], pen=pg.mkPen("r", width=2))
            self.roi_signal.setZValue(10)
            self.roi_noise.setZValue(10)
            self.view1.addItem(self.roi_signal)
            self.view1.addItem(self.roi_noise)
            self.roi_signal.sigRegionChanged.connect(self._mirror_rois)
            self.roi_noise.sigRegionChanged.connect(self._mirror_rois)
            self._mirror_rois()

        def _mirror_rois(self):
            for item in (self.roi_signal_mirror, self.roi_noise_mirror):
                if item is not None:
                    try:
                        self.view2.removeItem(item)
                    except Exception:
                        pass
            if self.roi_signal is None or self.roi_noise is None:
                return
            self.roi_signal_mirror = pg.RectROI(
                self.roi_signal.pos(), self.roi_signal.size(),
                pen=pg.mkPen("b", width=2), movable=False, resizable=False,
            )
            self.roi_noise_mirror = pg.RectROI(
                self.roi_noise.pos(), self.roi_noise.size(),
                pen=pg.mkPen("r", width=2), movable=False, resizable=False,
            )
            self.roi_signal_mirror.setZValue(10)
            self.roi_noise_mirror.setZValue(10)
            self.view2.addItem(self.roi_signal_mirror)
            self.view2.addItem(self.roi_noise_mirror)

        def _update_central_box_overlay(self):
            for view, attr in ((self.view1, "central_box1"), (self.view2, "central_box2")):
                old = getattr(self, attr)
                if old is not None:
                    try:
                        view.removeItem(old)
                    except Exception:
                        pass
                    setattr(self, attr, None)

            if self.roi_mode_combo.currentIndex() != 0:
                return

            pen = pg.mkPen(color=(255, 205, 0), width=2, style=Qt.DashLine)
            for view, img, attr in (
                (self.view1, self.current_img1, "central_box1"),
                (self.view2, self.current_img2, "central_box2"),
            ):
                if img is None:
                    continue
                try:
                    y0, y1, x0, x1 = compute_central_third_bbox(img.pixels.shape)
                    box = pg.RectROI(
                        [x0, y0], [x1 - x0, y1 - y0],
                        pen=pen, movable=False, resizable=False,
                    )
                    box.setZValue(9)
                    view.addItem(box)
                    setattr(self, attr, box)
                except Exception:
                    pass

        # ── Series loading (Stage 1 atomic + multi-format) ────────────────────

        def load_series(self, series_num: int):
            files, _ = QFileDialog.getOpenFileNames(
                self,
                f"Select Images for Series {series_num}",
                "",
                "Medical & Raster Images (*.dcm *.ima *.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All Files (*)",
            )
            if not files:
                return

            raster_files = [f for f in files if os.path.splitext(f)[1].lower() in RASTER_EXTENSIONS]
            dicom_files = [f for f in files if f not in raster_files]

            if raster_files and dicom_files:
                QMessageBox.critical(
                    self, "Mixed Selection Rejected",
                    "Do not mix DICOM and raster files inside a single series.",
                )
                return

            sorted_paths: List[str] = []
            series_label = ""

            if raster_files:
                # Validate readability atomically on first file + ensure all exist
                sorted_paths = sorted(raster_files, key=natural_sort_key)
                try:
                    probe = read_image(sorted_paths[0], apply_modality=self.apply_lut_cb.isChecked())
                except Exception as exc:
                    QMessageBox.critical(self, "Load Failed", f"Cannot read selected raster image:\n{exc}")
                    return
                if len(sorted_paths) == 1:
                    series_label = os.path.splitext(os.path.basename(sorted_paths[0]))[0]
                else:
                    series_label = os.path.basename(os.path.dirname(sorted_paths[0])) or "RasterSeries"
                suggested_r = probe.suggested_range
            else:
                if not HAVE_PYDICOM:
                    QMessageBox.critical(self, "pydicom Missing", "Install pydicom: pip install pydicom")
                    return
                entries = []
                series_uids = set()
                try:
                    for fp in dicom_files:
                        ds = pydicom.dcmread(fp, stop_before_pixels=True)
                        suid = str(getattr(ds, "SeriesInstanceUID", ""))
                        if suid:
                            series_uids.add(suid)
                        inst = int(getattr(ds, "InstanceNumber", 0))
                        sloc = float(getattr(ds, "SliceLocation", 0.0)) if hasattr(ds, "SliceLocation") else 0.0
                        if not series_label:
                            series_label = str(getattr(ds, "SeriesDescription", "") or "").strip()
                        entries.append((inst, sloc, natural_sort_key(fp), fp))
                except Exception as exc:
                    QMessageBox.critical(
                        self, "DICOM Load Aborted",
                        f"Selection rejected because a file failed metadata read:\n{exc}",
                    )
                    return

                if len(series_uids) > 1:
                    QMessageBox.critical(
                        self, "Multiple DICOM Series Detected",
                        f"Selection contains {len(series_uids)} distinct SeriesInstanceUID values.\n"
                        "Load one coherent series at a time.",
                    )
                    return

                entries.sort(key=lambda t: (t[0], t[1], t[2]))
                sorted_paths = [t[3] for t in entries]
                try:
                    probe = read_image(sorted_paths[0], apply_modality=self.apply_lut_cb.isChecked())
                except Exception as exc:
                    QMessageBox.critical(self, "DICOM Decode Failed", str(exc))
                    return
                suggested_r = probe.suggested_range

            if not series_label:
                series_label, ok = QInputDialog.getText(
                    self, "Series Label", f"Enter label for Series {series_num}:"
                )
                if not ok or not series_label.strip():
                    series_label = f"Series{series_num}"

            if series_num == 1:
                self.series1_paths = sorted_paths
                self.series_label1 = series_label
                self.current_slice1 = 0
                self.slider1.blockSignals(True)
                self.slider1.setRange(0, max(0, len(sorted_paths) - 1))
                self.slider1.setValue(0)
                self.slider1.blockSignals(False)
                # Suggest range R from Reference series
                self.range_spin.setValue(float(suggested_r))
            else:
                self.series2_paths = sorted_paths
                self.series_label2 = series_label
                self.current_slice2 = 0
                self.slider2.blockSignals(True)
                self.slider2.setRange(0, max(0, len(sorted_paths) - 1))
                self.slider2.setValue(0)
                self.slider2.blockSignals(False)

            self._reg_cache.clear()
            self._refresh_displays()

        # ── Display (Stage 2: separated from analysis array, handles negative & MONOCHROME1) ─

        def _on_modality_toggle(self):
            self._reg_cache.clear()
            self._refresh_displays()

        def _on_slider1(self, val: int):
            self.current_slice1 = val
            if val <= self.slider2.maximum() and self.series2_paths:
                self.slider2.blockSignals(True)
                self.slider2.setValue(val)
                self.slider2.blockSignals(False)
                self.current_slice2 = val
            self._refresh_displays()

        def _on_slider2(self, val: int):
            self.current_slice2 = val
            self._refresh_displays()

        def _render_array(self, view: pg.ImageView, arr: np.ndarray, photometric: str):
            """Render 2D array safely for negative values and MONOCHROME1 without mutating data."""
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                raise ValueError("Image contains no finite pixel values.")
            lo = float(np.min(finite))
            hi = float(np.max(finite))
            if hi <= lo:
                hi = lo + 1.0

            disp = (hi - arr + lo) if photometric == "MONOCHROME1" else arr
            view.setImage(disp.T, autoLevels=False, levels=(lo, hi))
            view.ui.histogram.gradient.loadPreset("grey")
            view.ui.histogram.setImageItem(view.imageItem)

        def _refresh_displays(self):
            if self.series1_paths and self.current_slice1 < len(self.series1_paths):
                try:
                    self.current_img1 = read_image(
                        self.series1_paths[self.current_slice1],
                        apply_modality=self.apply_lut_cb.isChecked(),
                    )
                    self._render_array(self.view1, self.current_img1.pixels, self.current_img1.photometric)
                    u = f" | Units: {self.current_img1.units}" if self.current_img1.units else ""
                    self.banner1.setText(
                        f"Ref: {self.series_label1} | {self.current_img1.fmt} "
                        f"({self.current_img1.modality or self.current_img1.bits_stored}-bit) | "
                        f"{self.current_img1.domain}{u}"
                    )
                    self.s1_lbl.setText(f"Ref slice: {self.current_slice1 + 1}/{len(self.series1_paths)}")
                except Exception as exc:
                    QMessageBox.critical(self, "Display Error (Series 1)", str(exc))

            if self.series2_paths and self.current_slice2 < len(self.series2_paths):
                try:
                    self.current_img2 = read_image(
                        self.series2_paths[self.current_slice2],
                        apply_modality=self.apply_lut_cb.isChecked(),
                    )
                    self._render_array(self.view2, self.current_img2.pixels, self.current_img2.photometric)
                    u = f" | Units: {self.current_img2.units}" if self.current_img2.units else ""
                    self.banner2.setText(
                        f"Test: {self.series_label2} | {self.current_img2.fmt} "
                        f"({self.current_img2.modality or self.current_img2.bits_stored}-bit) | "
                        f"{self.current_img2.domain}{u}"
                    )
                    self.s2_lbl.setText(f"Test slice: {self.current_slice2 + 1}/{len(self.series2_paths)}")
                except Exception as exc:
                    QMessageBox.critical(self, "Display Error (Series 2)", str(exc))

            self._update_central_box_overlay()

        # ── Event filter ──────────────────────────────────────────────────────

        def eventFilter(self, source, event):
            if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.analyze_current_slice()
                return True
            return super().eventFilter(source, event)

        # ── Core slice pair evaluation ────────────────────────────────────────

        def _check_domain_compatibility(self, img1: LoadedImage, img2: LoadedImage) -> bool:
            if img1.domain != img2.domain:
                reply = QMessageBox.warning(
                    self,
                    "Cross-Domain Comparison Warning",
                    f"Series 1 is '{img1.domain}' ({img1.fmt}, {img1.rescale_info}),\n"
                    f"while Series 2 is '{img2.domain}' ({img2.fmt}, {img2.rescale_info}).\n\n"
                    "Comparing quantitative modality pixels directly against display-domain "
                    "screenshots can produce misleading MSE/pSNR/ROI metrics.\n\n"
                    "Continue anyway?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                return reply == QMessageBox.Yes
            return True

        def _evaluate_pair(
            self,
            idx1: int,
            idx2: int,
            exam_id: str,
            confirm_resize: bool = True,
            show_overlays: bool = True,
        ) -> Optional[Dict[str, Any]]:
            p1 = self.series1_paths[idx1]
            p2 = self.series2_paths[idx2]
            apply_lut = self.apply_lut_cb.isChecked()
            use_reg = self.reg_cb.isChecked()
            data_range = float(self.range_spin.value())

            img1 = read_image(p1, apply_modality=apply_lut)
            img2 = read_image(p2, apply_modality=apply_lut)

            if confirm_resize and not self._check_domain_compatibility(img1, img2):
                return None

            cache_key = (p1, p2, use_reg, apply_lut)
            if cache_key in self._reg_cache:
                arr2_aligned, mask2_aligned, reg_status = self._reg_cache[cache_key]
            else:
                if use_reg:
                    arr2_aligned, mask2_aligned, reg_status = register_rigid(
                        img1.pixels, img2.pixels, img2.valid_mask
                    )
                elif img1.pixels.shape != img2.pixels.shape:
                    if confirm_resize:
                        ans = QMessageBox.question(
                            self, "Image Size Mismatch",
                            f"Series 1 is {img1.pixels.shape} and Series 2 is {img2.pixels.shape}.\n"
                            "Resample Series 2 by pixel shape only (no physical geometry registration)?",
                            QMessageBox.Yes | QMessageBox.No,
                            QMessageBox.No,
                        )
                        if ans != QMessageBox.Yes:
                            return None
                    arr2_aligned, mask2_aligned = resample_to_match(
                        img2.pixels, img1.pixels.shape, img2.valid_mask
                    )
                    reg_status = f"Resized({img2.pixels.shape}->{img1.pixels.shape})"
                else:
                    arr2_aligned = img2.pixels
                    mask2_aligned = img2.valid_mask
                    reg_status = "Native"

                self._reg_cache.clear()
                self._reg_cache[cache_key] = (arr2_aligned, mask2_aligned, reg_status)

            overlap_mask = img1.valid_mask & mask2_aligned

            if show_overlays and self.show_aligned_cb.isChecked():
                self._render_array(self.view2, arr2_aligned, img2.photometric)

            # Validate manual Signal & Noise ROIs for Group 6 ROI physics metrics
            roi1 = roi2 = None
            try:
                sy0, sy1, sx0, sx1 = validate_rect_roi_bounds(
                    (self.roi_signal.pos().x(), self.roi_signal.pos().y()),
                    (self.roi_signal.size().x(), self.roi_signal.size().y()),
                    img1.pixels.shape,
                    angle_deg=self.roi_signal.angle(),
                    min_dim=1,
                    roi_name="Blue Signal ROI",
                )
                ny0, ny1, nx0, nx1 = validate_rect_roi_bounds(
                    (self.roi_noise.pos().x(), self.roi_noise.pos().y()),
                    (self.roi_noise.size().x(), self.roi_noise.size().y()),
                    img1.pixels.shape,
                    angle_deg=self.roi_noise.angle(),
                    min_dim=1,
                    roi_name="Red Noise ROI",
                )
                sig_m = overlap_mask[sy0:sy1, sx0:sx1]
                noi_m = overlap_mask[ny0:ny1, nx0:nx1]
                roi1 = compute_roi_metrics(img1.pixels[sy0:sy1, sx0:sx1][sig_m], img1.pixels[ny0:ny1, nx0:nx1][noi_m])
                roi2 = compute_roi_metrics(arr2_aligned[sy0:sy1, sx0:sx1][sig_m], arr2_aligned[ny0:ny1, nx0:nx1][noi_m])
                if show_overlays and (roi1["std_noi"] == 0.0 or roi2["std_noi"] == 0.0):
                    QMessageBox.warning(
                        self, "Zero Noise SD",
                        "Noise ROI has zero standard deviation in at least one image; "
                        "SNR/SDNR/CNR will be recorded as NaN.",
                    )
            except ROIValidationError as exc:
                # Only block if user explicitly chose Manual Signal ROI mode; otherwise record NaN ROI stats
                if self.roi_mode_combo.currentIndex() == 1:
                    raise
                roi1 = roi2 = None

            # Select IQM evaluation crop
            mode_idx = self.roi_mode_combo.currentIndex()
            if mode_idx == 0:
                y0, y1, x0, x1 = compute_central_third_bbox(img1.pixels.shape)
                roi_label = f"Central1/3({y1-y0}x{x1-x0})"
                c1 = img1.pixels[y0:y1, x0:x1]
                c2 = arr2_aligned[y0:y1, x0:x1]
                cm = overlap_mask[y0:y1, x0:x1]
            elif mode_idx == 1:
                y0, y1, x0, x1 = validate_rect_roi_bounds(
                    (self.roi_signal.pos().x(), self.roi_signal.pos().y()),
                    (self.roi_signal.size().x(), self.roi_signal.size().y()),
                    img1.pixels.shape,
                    angle_deg=self.roi_signal.angle(),
                    min_dim=3,
                    roi_name="Blue Signal ROI",
                )
                roi_label = f"SignalROI({y1-y0}x{x1-x0})"
                c1 = img1.pixels[y0:y1, x0:x1]
                c2 = arr2_aligned[y0:y1, x0:x1]
                cm = overlap_mask[y0:y1, x0:x1]
            else:
                roi_label = f"Full({img1.pixels.shape[0]}x{img1.pixels.shape[1]})"
                c1, c2, cm = img1.pixels, arr2_aligned, overlap_mask

            hist_bounds = (0.0, data_range) if self.fixed_hist_cb.isChecked() else None
            method_tag = (
                f"{TOOL_VERSION};S1:{img1.fmt}/{img1.rescale_info};"
                f"S2:{img2.fmt}/{img2.rescale_info};R={data_range:g};"
                f"Hist={'fixed' if hist_bounds else 'pair'}"
            )

            metrics = compute_all_metrics(
                c1, c2,
                data_range=data_range,
                valid_mask=cm,
                hist_fixed_bounds=hist_bounds,
                roi1=roi1,
                roi2=roi2,
                method_tag=method_tag,
            )

            self._append_measurement_row(
                exam_id=exam_id,
                slice_str=f"{idx1 + 1}/{idx2 + 1}",
                roi_label=roi_label,
                reg_status=reg_status,
                metrics=metrics,
            )

            if show_overlays:
                diag = diagnose_pair_metrics(metrics)
                diag_styles = {
                    "ok": "padding: 5px 8px; background: #eaf7ee; border: 1px solid #6cc080; font-size: 11px; color: #164d26;",
                    "info": "padding: 5px 8px; background: #f3f5f8; border: 1px solid #d0d7de; font-size: 11px; color: #333;",
                    "warn": "padding: 5px 8px; background: #fff7e6; border: 1px solid #e0a020; font-size: 11px; color: #664200;",
                    "alert": "padding: 5px 8px; background: #fdecec; border: 1px solid #d86060; font-size: 11px; color: #7a1414;",
                }
                self.diagnosis_lbl.setStyleSheet(diag_styles.get(diag.severity, diag_styles["info"]))
                self.diagnosis_lbl.setText(f"Diagnosis: {diag.headline} — {diag.details}")

                self.status_bar.setText(
                    f"Slice {idx1+1}/{idx2+1} [{roi_label}] | "
                    f"SSIM={metrics['SSIM']:.4f} (P01={metrics['SSIM_P01']:.4f}) | "
                    f"pSNR_Paper={metrics['pSNR_PaperMaxRef']:.2f} dB | "
                    f"SAM={metrics['SAM_rad']:.4f} rad | "
                    f"VIF={metrics['VIF_Approx']:.4f} | "
                    f"P99_AD={metrics['P99_AD']:.2f} | Reg={reg_status}"
                )
                if self.show_ssim_cb.isChecked() and metrics["_ssim_map"] is not None:
                    self._show_map(
                        "ssim_window", metrics["_ssim_map"],
                        f"SSIM Map [{roi_label}] mean={metrics['SSIM']:.4f}, "
                        f"P05={metrics['SSIM_P05']:.4f}, P01={metrics['SSIM_P01']:.4f}",
                        (-1.0, 1.0), "bipolar",
                        hotspot_mode="min", valid_mask=cm,
                    )
                if self.show_reldiff_cb.isChecked() and metrics["_rel_diff_map"] is not None:
                    rmap = metrics["_rel_diff_map"]
                    hi = max(float(np.percentile(rmap, 99.5)), 0.1)
                    self._show_map(
                        "reldiff_window", rmap,
                        f"Relative Difference % (White et al. Fig. 5) [{roi_label}] "
                        f"mean={metrics['RelDiff_MeanPct']:.2f}%, P99={metrics['RelDiff_P99Pct']:.2f}%",
                        (0.0, hi), "grey",
                        hotspot_mode="max", valid_mask=cm,
                    )
                if self.show_diff_cb.isChecked() and metrics["_diff_map"] is not None:
                    dmap = metrics["_diff_map"]
                    amax = float(np.max(np.abs(dmap))) or 1.0
                    self._show_map(
                        "diff_window", dmap,
                        f"Signed Difference (Test - Ref) [{roi_label}] MAD={metrics['MAD']:.2f}, P99={metrics['P99_AD']:.2f}",
                        (-amax, amax), "bipolar",
                        hotspot_mode="max_abs", valid_mask=cm,
                    )

            return metrics

        def analyze_current_slice(self):
            if not self.series1_paths or not self.series2_paths:
                QMessageBox.warning(self, "Missing Data", "Load both Series 1 (Ref) and Series 2 (Test) first.")
                return
            exam_id = f"{self.series_label2 or 'Test'}"
            try:
                self._evaluate_pair(
                    self.current_slice1, self.current_slice2,
                    exam_id=exam_id, confirm_resize=True, show_overlays=True,
                )
            except (ROIValidationError, RegistrationError, ImageFormatError, ValueError) as exc:
                QMessageBox.critical(self, "Analysis Stopped", str(exc))
            except Exception as exc:
                QMessageBox.critical(self, "Unexpected Error", f"{exc}\n\n{traceback.format_exc()[-600:]}")

        def analyze_entire_series(self):
            if not self.series1_paths or not self.series2_paths:
                QMessageBox.warning(self, "Missing Data", "Load both Series 1 (Ref) and Series 2 (Test) first.")
                return
            n1, n2 = len(self.series1_paths), len(self.series2_paths)
            n_pairs = min(n1, n2)
            if n1 != n2:
                ans = QMessageBox.warning(
                    self, "Slice Count Mismatch",
                    f"Series 1 has {n1} slices and Series 2 has {n2} slices.\n"
                    f"Proceed with the first {n_pairs} index-matched pairs?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if ans != QMessageBox.Yes:
                    return

            default_exam = f"{self.series_label2 or 'Exam'}_{len(self.measurements) + 1}"
            exam_id, ok = QInputDialog.getText(
                self, "Batch Exam ID",
                f"Enter ExamID for these {n_pairs} slices (used to group per-exam box plots in Shewhart chart):",
                text=default_exam,
            )
            if not ok or not exam_id.strip():
                return
            exam_id = exam_id.strip()

            # Check domain/size compatibility once up front
            try:
                img1_0 = read_image(self.series1_paths[0], apply_modality=self.apply_lut_cb.isChecked())
                img2_0 = read_image(self.series2_paths[0], apply_modality=self.apply_lut_cb.isChecked())
                if not self._check_domain_compatibility(img1_0, img2_0):
                    return
                if not self.reg_cb.isChecked() and img1_0.pixels.shape != img2_0.pixels.shape:
                    ans = QMessageBox.question(
                        self, "Image Size Mismatch",
                        f"Series 1 is {img1_0.pixels.shape} and Series 2 is {img2_0.pixels.shape}.\n"
                        "Allow shape-only resizing for all slices in this batch?",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                    )
                    if ans != QMessageBox.Yes:
                        return
            except Exception as exc:
                QMessageBox.critical(self, "Batch Aborted", str(exc))
                return

            done = 0
            try:
                for i in range(n_pairs):
                    self.status_bar.setText(f"Batch '{exam_id}': slice {i + 1}/{n_pairs}...")
                    QApplication.processEvents()
                    self._evaluate_pair(i, i, exam_id=exam_id, confirm_resize=False, show_overlays=False)
                    done += 1
            except Exception as exc:
                QMessageBox.critical(
                    self, "Batch Stopped on Error",
                    f"Completed {done}/{n_pairs} slices before error on slice {done + 1}:\n{exc}",
                )
                return

            self.status_bar.setText(f"Batch '{exam_id}' finished: {done} slice pairs added.")
            if self.chart_window is not None and self.chart_window.isVisible():
                self.chart_window.refresh()

        def _show_map(
            self,
            attr_name: str,
            arr: np.ndarray,
            title: str,
            levels: Tuple[float, float],
            preset: str,
            hotspot_mode: Optional[str] = None,
            valid_mask: Optional[np.ndarray] = None,
        ):
            old = getattr(self, attr_name, None)
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            win = QMainWindow()
            view = pg.ImageView()
            view.setImage(arr.T, autoLevels=False, levels=levels)
            view.ui.histogram.gradient.loadPreset(preset)

            if hotspot_mode is not None:
                src_arr = np.abs(arr) if hotspot_mode == "max_abs" else arr
                hm = "min" if hotspot_mode == "min" else "max"
                hs = find_worst_hotspot(src_arr, mode=hm, valid_mask=valid_mask, frac=0.01)
                if hs is not None:
                    r0, r1, c0, c1 = hs["bbox"]
                    pr, pc = hs["peak_r"], hs["peak_c"]
                    pval = float(arr[pr, pc])
                    box = pg.RectROI(
                        [c0, r0], [c1 - c0, r1 - r0],
                        pen=pg.mkPen(color=(255, 0, 220), width=2, style=Qt.DashLine),
                        movable=False, resizable=False,
                    )
                    box.setZValue(20)
                    view.addItem(box)
                    marker = pg.ScatterPlotItem(
                        x=[pc + 0.5], y=[pr + 0.5],
                        symbol="+", size=14,
                        pen=pg.mkPen(color=(255, 0, 220), width=2),
                    )
                    marker.setZValue(21)
                    view.addItem(marker)
                    title = f"{title} | Worst-1% hotspot @(r={pr}, c={pc}, val={pval:.4g})"

            win.setWindowTitle(title)
            win.setCentralWidget(view)
            win.resize(620, 660)
            win.show()
            setattr(self, attr_name, win)

        # ── Measurements table & CSV export (fixed column alignment) ──────────

        def _fmt(self, v: Any) -> str:
            if v is None:
                return "N/A"
            if isinstance(v, float):
                if np.isnan(v) or np.isinf(v):
                    return str(v)
                return f"{v:.5g}"
            return str(v)

        def _append_measurement_row(
            self,
            exam_id: str,
            slice_str: str,
            roi_label: str,
            reg_status: str,
            metrics: Dict[str, Any],
        ):
            row: List[str] = [
                exam_id,
                f"{self.series_label1} vs {self.series_label2}",
                slice_str,
                roi_label,
                reg_status,
                f"{metrics.get('_valid_pct', 100.0):.2f}",
                metrics.get("_method_tag", ""),
            ]
            for key in METRIC_KEYS:
                row.append(self._fmt(metrics.get(key)))
            errs = metrics.get("_errors", {})
            row.append("; ".join(f"{k}:{v}" for k, v in errs.items()) if errs else "OK")
            assert len(row) == len(COLUMNS), "Row length must match COLUMNS exactly"

            self.measurements.append(row)
            self._ensure_measurements_window()
            table = self._table_widget
            assert table is not None
            r = table.rowCount()
            table.setRowCount(r + 1)
            for c, val in enumerate(row):
                table.setItem(r, c, QTableWidgetItem(val))
            table.scrollToBottom()

            if self.chart_window is not None and self.chart_window.isVisible():
                self.chart_window.refresh()

        def _ensure_measurements_window(self):
            if self.measurements_window is not None and self.measurements_window.isVisible():
                return
            self.measurements_window = QMainWindow()
            self.measurements_window.setWindowTitle("Measurements Table (Grouped — White et al. 2025 + Extensions)")
            self.measurements_window.resize(1460, 480)
            self._table_widget = QTableWidget()
            self._table_widget.setColumnCount(len(COLUMNS))
            self._table_widget.setHorizontalHeaderLabels(COLUMNS)
            # Tooltip each metric header with group, provenance, and relationship
            for c, col_name in enumerate(COLUMNS):
                hdr = self._table_widget.horizontalHeaderItem(c)
                if hdr is not None and col_name in METRIC_BY_KEY:
                    sp = METRIC_BY_KEY[col_name]
                    hdr.setToolTip(f"[{sp.group}] {sp.provenance}\n{sp.direction}\n{sp.relationship}")
            self._table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

            btn_row = QHBoxLayout()
            for label, slot in (
                ("Save to CSV", self._save_csv),
                ("Copy to Clipboard", self._copy_clipboard),
                ("Add Summary Row", self._append_summary_row),
                ("Open Control Chart", self._open_chart),
                ("Clear Table", self._clear_measurements),
            ):
                b = QPushButton(label)
                b.clicked.connect(slot)
                btn_row.addWidget(b)

            layout = QVBoxLayout()
            layout.addWidget(self._table_widget)
            layout.addLayout(btn_row)
            w = QWidget()
            w.setLayout(layout)
            self.measurements_window.setCentralWidget(w)
            # Populate existing rows if window was closed and reopened
            self._table_widget.setRowCount(len(self.measurements))
            for r, row in enumerate(self.measurements):
                for c, val in enumerate(row):
                    self._table_widget.setItem(r, c, QTableWidgetItem(val))
            self.measurements_window.show()

        def _append_summary_row(self):
            if not self.measurements:
                QMessageBox.information(self, "No Data", "Analyze at least one slice first.")
                return
            self._ensure_measurements_window()
            table = self._table_widget
            assert table is not None

            # Strictly aligned to COLUMNS (fixes v4's off-by-one shift bug)
            summary: List[str] = []
            for ci, col in enumerate(COLUMNS):
                if col == "ExamID":
                    summary.append("SUMMARY")
                elif col == "Series":
                    summary.append(f"n={len(self.measurements)} rows")
                elif col in META_COLUMNS or col == "Errors":
                    summary.append("—")
                else:
                    vals = []
                    for row in self.measurements:
                        try:
                            v = float(row[ci])
                            if np.isfinite(v):
                                vals.append(v)
                        except (ValueError, TypeError, IndexError):
                            pass
                    if vals:
                        summary.append(f"{np.mean(vals):.4g} +/- {np.std(vals):.4g}")
                    else:
                        summary.append("N/A")

            assert len(summary) == len(COLUMNS)
            r = table.rowCount()
            table.setRowCount(r + 1)
            for c, val in enumerate(summary):
                item = QTableWidgetItem(val)
                item.setBackground(QColor(220, 235, 255))
                table.setItem(r, c, item)
            table.scrollToBottom()

        def _clear_measurements(self):
            if not self.measurements:
                return
            ans = QMessageBox.question(
                self, "Clear Measurements", "Clear all recorded rows?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if ans == QMessageBox.Yes:
                self.measurements.clear()
                if self._table_widget is not None:
                    self._table_widget.setRowCount(0)
                if self.chart_window is not None and self.chart_window.isVisible():
                    self.chart_window.refresh()

        def _open_chart(self):
            if self.chart_window is None or not self.chart_window.isVisible():
                self.chart_window = ChartWindow(self.measurements, parent=None)
            self.chart_window.show()
            self.chart_window.raise_()
            self.chart_window.refresh()

        def _copy_clipboard(self):
            lines = ["\t".join(COLUMNS)] + ["\t".join(r) for r in self.measurements]
            QApplication.clipboard().setText("\n".join(lines))
            QMessageBox.information(self, "Copied", "Measurements copied to clipboard.")

        def _save_csv(self):
            path, _ = QFileDialog.getSaveFileName(self, "Save Measurements CSV", "", "CSV Files (*.csv)")
            if not path:
                return
            try:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(COLUMNS)
                    for row in self.measurements:
                        w.writerow(row)
                QMessageBox.information(self, "Saved", f"Saved {len(self.measurements)} rows to {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Save Error", str(exc))


# ═══════════════════════════════════════════════════════════════════════════════
#  Built-In Self-Test Suite (--selftest)
# ═══════════════════════════════════════════════════════════════════════════════

def run_selftest() -> int:
    import tempfile
    import unittest

    class SelfTests(unittest.TestCase):
        def test_identical_images_exact_identities(self):
            rng = np.random.default_rng(0)
            img = rng.uniform(50.0, 1200.0, size=(128, 128)).astype(F32)
            m = compute_all_metrics(img, img, data_range=4095.0)
            self.assertEqual(m["MSE"], 0.0)
            self.assertEqual(m["FN"], 0.0)
            self.assertEqual(m["MAD"], 0.0)
            self.assertEqual(m["P99_AD"], 0.0)
            self.assertEqual(m["MaxAD"], 0.0)
            self.assertTrue(math.isinf(m["pSNR_PaperMaxRef"]))
            self.assertTrue(math.isinf(m["pSNR_FixedRange"]))
            self.assertAlmostEqual(m["SSIM"], 1.0, places=6)
            self.assertAlmostEqual(m["SSIM_P05"], 1.0, places=6)
            self.assertAlmostEqual(m["SSIM_P01"], 1.0, places=6)
            self.assertAlmostEqual(m["VIF_Approx"], 1.0, places=5)
            self.assertAlmostEqual(m["SAM_rad"], 0.0, places=6)
            self.assertAlmostEqual(m["BCD"], 0.0, places=6)
            self.assertAlmostEqual(m["BC"], 1.0, places=6)
            self.assertAlmostEqual(m["BD"], 0.0, places=6)
            self.assertAlmostEqual(m["Chi2"], 0.0, places=6)
            self.assertAlmostEqual(m["WJS"], 1.0, places=6)
            self.assertAlmostEqual(m["LinSlope"], 1.0, places=6)
            self.assertAlmostEqual(m["LinIntercept"], 0.0, places=5)
            self.assertAlmostEqual(m["Pearson_r"], 1.0, places=6)

        def test_mathematical_relationships_verified(self):
            rng = np.random.default_rng(1)
            a = rng.uniform(100.0, 2000.0, size=(64, 64)).astype(F32)
            b = a + rng.normal(0.0, 25.0, size=(64, 64)).astype(F32)
            m = compute_all_metrics(a, b, data_range=4095.0)
            # FN == sqrt(N * MSE)
            self.assertAlmostEqual(m["FN"], math.sqrt(a.size * m["MSE"]), places=4)
            # BD == -ln(BC)
            self.assertAlmostEqual(m["BD"], -math.log(m["BC"]), places=6)
            # SAM_deg == degrees(SAM_rad)
            self.assertAlmostEqual(m["SAM_deg"], math.degrees(m["SAM_rad"]), places=6)
            # pSNR_PaperMaxRef uses max(a)
            expected_psnr = 10.0 * math.log10((float(np.max(a)) ** 2) / m["MSE"])
            self.assertAlmostEqual(m["pSNR_PaperMaxRef"], expected_psnr, places=5)

        def test_localised_artefact_caught_by_extensions(self):
            yy, xx = np.mgrid[0:128, 0:128]
            base = (600.0 + 400.0 * np.sin(xx / 10.0) * np.cos(yy / 10.0)).astype(F32)
            pert = base.copy()
            # Focal 16x16 artefact (~1.5% of image)
            pert[56:72, 56:72] += 350.0
            m = compute_all_metrics(base, pert, data_range=4095.0)
            # Global mean SSIM stays very high while P01 SSIM and P99_AD drop/jump clearly
            self.assertGreater(m["SSIM"], 0.96)
            self.assertLess(m["SSIM_P01"], m["SSIM"] - 0.05)
            self.assertGreater(m["P99_AD"], 100.0)

        def test_rgba_transparency_rejected_and_natural_sort(self):
            self.assertEqual(
                sorted(["img10.png", "img2.png", "img1.png"], key=natural_sort_key),
                ["img1.png", "img2.png", "img10.png"],
            )
            if not HAVE_PIL:
                self.skipTest("Pillow not installed")
            with tempfile.TemporaryDirectory() as td:
                rgba = np.full((16, 16, 4), 255, dtype=np.uint8)
                rgba[0, 0, 3] = 128  # real partial transparency
                p = os.path.join(td, "alpha.png")
                PILImage.fromarray(rgba, mode="RGBA").save(p)
                with self.assertRaises(ImageFormatError):
                    read_image(p)

        def test_pure_gain_change_exposed_by_linslope(self):
            rng = np.random.default_rng(2)
            a = rng.uniform(100.0, 1000.0, size=(64, 64)).astype(F32)
            b = (1.15 * a).astype(F32)
            m = compute_all_metrics(a, b, data_range=4095.0)
            self.assertAlmostEqual(m["SAM_rad"], 0.0, places=5)  # SAM is blind to uniform gain
            self.assertAlmostEqual(m["LinSlope"], 1.15, places=4)
            self.assertAlmostEqual(m["Pearson_r"], 1.0, places=5)

        def test_signed_ct_hu_domain_guards(self):
            rng = np.random.default_rng(3)
            a = rng.uniform(-1000.0, 1200.0, size=(64, 64)).astype(F32)
            b = (a + rng.normal(0.0, 10.0, size=(64, 64))).astype(F32)
            m = compute_all_metrics(a, b, data_range=4095.0)
            self.assertTrue(math.isnan(m["BCD"]))  # Bray-Curtis safely rejected on signed HU
            self.assertIn("BCD", m["_errors"])
            self.assertTrue(math.isfinite(m["SSIM"]))
            self.assertTrue(math.isfinite(m["pSNR_FixedRange"]))

        def test_valid_mask_excludes_padding_or_border_zeros(self):
            rng = np.random.default_rng(4)
            a = rng.uniform(200.0, 800.0, size=(64, 64)).astype(F32)
            b = a.copy()
            # Corrupt border with -2000 padding / registration zero fill
            b[:4, :] = 0.0
            mask = np.ones_like(a, dtype=bool)
            mask[:4, :] = False
            m = compute_all_metrics(a, b, data_range=4095.0, valid_mask=mask)
            self.assertEqual(m["MSE"], 0.0)
            self.assertAlmostEqual(m["SSIM"], 1.0, places=6)
            self.assertAlmostEqual(m["_valid_pct"], 100.0 * 60 / 64, places=2)

        def test_central_third_roi_matches_white2025(self):
            y0, y1, x0, x1 = compute_central_third_bbox((640, 640))
            self.assertEqual(y1 - y0, 214)
            self.assertEqual(x1 - x0, 214)

        def test_roi_validation_rejects_out_of_bounds_and_rotated(self):
            with self.assertRaises(ROIValidationError):
                validate_rect_roi_bounds((-2, 10), (20, 20), (100, 100))
            with self.assertRaises(ROIValidationError):
                validate_rect_roi_bounds((10, 10), (20, 20), (100, 100), angle_deg=5.0)
            self.assertEqual(
                validate_rect_roi_bounds((10.2, 10.2), (19.6, 19.6), (100, 100)),
                (10, 30, 10, 30),
            )

        def test_shewhart_rules_1_to_4(self):
            # Reference cohort with mean=10.0, sd=1.0
            ref = [9.0, 11.0, 9.0, 11.0, 10.0, 10.0]  # mean=10, ddof=1 sd=0.8944
            # Test sequence: normal, single >2SD (AMBER), 3SD (RED R1+R2),
            # two consecutive >2SD (RED R3), four consecutive >1SD (RED R4)
            tests = [10.1, 12.1, 10.0, 13.5, 10.0, 12.0, 12.1, 10.0, 11.1, 11.2, 11.3, 11.4]
            vals = ref + tests
            labels = [f"E{i+1}" for i in range(len(vals))]
            res = evaluate_shewhart_rules(labels, vals, ref_count=len(ref), use_log=False)
            post = res.points[len(ref):]
            self.assertEqual(post[0].status, "GREEN")
            self.assertEqual(post[1].status, "AMBER")
            self.assertEqual(post[1].triggered_rules, [1])
            self.assertEqual(post[3].status, "RED")
            self.assertIn(2, post[3].triggered_rules)
            self.assertEqual(post[6].status, "RED")
            self.assertIn(3, post[6].triggered_rules)
            self.assertEqual(post[11].status, "RED")
            self.assertIn(4, post[11].triggered_rules)

        def test_raster_png_and_16bit_tiff_preservation(self):
            if not HAVE_PIL:
                self.skipTest("Pillow not installed")
            with tempfile.TemporaryDirectory() as td:
                # 8-bit RGB PNG -> luminance
                rgb = np.zeros((32, 32, 3), dtype=np.uint8)
                rgb[..., 0] = 100
                rgb[..., 1] = 150
                rgb[..., 2] = 200
                png_path = os.path.join(td, "shot.png")
                PILImage.fromarray(rgb, mode="RGB").save(png_path)
                li = read_image(png_path)
                self.assertEqual(li.fmt, "PNG")
                self.assertEqual(li.bits_stored, 8)
                expected_luma = 0.299 * 100 + 0.587 * 150 + 0.114 * 200
                self.assertAlmostEqual(float(li.pixels[0, 0]), expected_luma, places=3)

                # Unsigned 16-bit TIFF exact preservation
                u16 = np.array([[0, 4095], [32768, 65535]], dtype=np.uint16)
                u16_big = np.repeat(np.repeat(u16, 8, axis=0), 8, axis=1)
                tif_path = os.path.join(td, "data16.tif")
                PILImage.fromarray(u16_big).save(tif_path)
                li16 = read_image(tif_path)
                self.assertEqual(li16.bits_stored, 16)
                self.assertEqual(float(li16.pixels[0, 0]), 0.0)
                self.assertEqual(float(li16.pixels[0, -1]), 4095.0)
                self.assertEqual(float(li16.pixels[-1, 0]), 32768.0)
                self.assertEqual(float(li16.pixels[-1, -1]), 65535.0)

        def test_dicom_rescale_padding_and_polarity(self):
            if not HAVE_PYDICOM:
                self.skipTest("pydicom not installed")
            from pydicom.dataset import FileDataset, FileMetaDataset
            from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid

            with tempfile.TemporaryDirectory() as td:
                dcm_path = os.path.join(td, "ct_test.dcm")
                meta = FileMetaDataset()
                meta.MediaStorageSOPClassUID = CTImageStorage
                meta.MediaStorageSOPInstanceUID = generate_uid()
                meta.TransferSyntaxUID = ExplicitVRLittleEndian
                ds = FileDataset(dcm_path, {}, file_meta=meta, preamble=b"\0" * 128)
                ds.SOPClassUID = meta.MediaStorageSOPClassUID
                ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
                ds.Modality = "CT"
                ds.PhotometricInterpretation = "MONOCHROME2"
                ds.SamplesPerPixel = 1
                ds.Rows = 8
                ds.Columns = 8
                ds.BitsAllocated = 16
                ds.BitsStored = 12
                ds.HighBit = 11
                ds.PixelRepresentation = 0
                ds.RescaleSlope = 1.0
                ds.RescaleIntercept = -1024.0
                ds.PixelPaddingValue = 0
                arr = np.full((8, 8), 1024, dtype=np.uint16)
                arr[0, :] = 0  # padded top row
                ds.PixelData = arr.tobytes()
                ds.save_as(dcm_path)

                li = read_image(dcm_path, apply_modality=True)
                self.assertEqual(li.fmt, "DICOM")
                self.assertEqual(li.domain, "Quantitative-Modality")
                self.assertEqual(li.units, "HU")
                self.assertEqual(li.padding_excluded_count, 8)
                self.assertFalse(bool(np.any(li.valid_mask[0, :])))
                self.assertAlmostEqual(float(li.pixels[4, 4]), 0.0, places=3)

        def test_columns_catalog_integrity(self):
            self.assertEqual(len(COLUMNS), len(META_COLUMNS) + len(METRIC_KEYS) + 1)
            self.assertEqual(len(set(COLUMNS)), len(COLUMNS))
            for preset_name, keys in CHART_PRESETS:
                self.assertTrue(len(keys) >= 2, f"Preset {preset_name} too small")
                for k in keys:
                    self.assertIn(k, METRIC_BY_KEY, f"Preset {preset_name} has unknown key {k}")

        def test_scale_compatibility_checks(self):
            # 1. Compatible same-scale SSIM variants should PASS cleanly
            res_ok = check_scale_compatibility({
                "SSIM": [0.92, 0.91, 0.90, 0.89, 0.85],
                "SSIM_P05": [0.86, 0.85, 0.84, 0.82, 0.78],
                "SSIM_P01": [0.80, 0.79, 0.77, 0.76, 0.70],
            })
            self.assertTrue(res_ok.compatible)
            self.assertFalse(res_ok.polarity_mixed)

            # 2. Mismatched magnitude (MSE ~120 vs SSIM ~0.9) must FAIL
            res_mag = check_scale_compatibility({
                "MSE": [110.0, 125.0, 118.0, 140.0],
                "SSIM": [0.91, 0.90, 0.905, 0.88],
            })
            self.assertFalse(res_mag.compatible)
            self.assertGreater(res_mag.mag_ratio, 5.0)
            self.assertTrue(res_mag.polarity_mixed)

            # 3. Disjoint value bands (e.g. ln(SSIM) vs ln(pSNR)) must FAIL
            res_gap = check_scale_compatibility({
                "SSIM": [-0.35, -0.32, -0.30, -0.38],
                "pSNR_PaperMaxRef": [3.05, 3.12, 3.09, 3.15],
            })
            self.assertFalse(res_gap.compatible)

            # 4. Span mismatch (same magnitude ~1.0, but one spans 0.4 and another spans 0.01) must FAIL
            res_span = check_scale_compatibility({
                "SSIM": [0.95, 0.955, 0.96, 0.952],
                "VIF_Approx": [0.60, 0.75, 0.92, 0.98],
            })
            self.assertFalse(res_span.compatible)
            self.assertGreater(res_span.span_ratio, 5.0)

            # 5. Subset filter keeps SSIM_P05 with SSIM, drops MSE & pSNR
            kept = select_scale_compatible_subset(
                "SSIM",
                {
                    "SSIM": [0.92, 0.91, 0.90, 0.87],
                    "SSIM_P05": [0.86, 0.85, 0.84, 0.80],
                    "MSE": [110.0, 120.0, 115.0, 150.0],
                    "pSNR_PaperMaxRef": [28.0, 27.5, 28.2, 26.5],
                },
            )
            self.assertEqual(kept, ["SSIM", "SSIM_P05"])

        def test_v72_back_transform_and_pct_delta(self):
            # Log space: exp(ln(1.10) - ln(1.00)) - 1 = +10%
            self.assertAlmostEqual(back_transform_value(math.log(2.5), True), 2.5, places=6)
            self.assertAlmostEqual(back_transform_value(2.5, False), 2.5, places=6)
            pct_log = compute_pct_delta_vs_ref(math.log(1.10), math.log(1.00), use_log=True)
            self.assertAlmostEqual(pct_log, 10.0, places=5)
            pct_lin = compute_pct_delta_vs_ref(0.95, 1.00, use_log=False)
            self.assertAlmostEqual(pct_lin, -5.0, places=5)
            self.assertTrue(math.isnan(compute_pct_delta_vs_ref(1.0, 0.0, use_log=False)))

        def test_v72_diagnose_pair_metrics(self):
            # 1. Identical
            d_id = diagnose_pair_metrics({"SSIM": 1.0, "RelDiff_P99Pct": 0.0, "P99_AD": 0.0})
            self.assertEqual(d_id.severity, "ok")
            self.assertIn("identical", d_id.flags)

            # 2. Global gain scaling
            d_gain = diagnose_pair_metrics({
                "SSIM": 0.96, "SSIM_P01": 0.94, "Pearson_r": 0.999,
                "LinSlope": 1.20, "LinIntercept": 0.0, "Mean1": 100.0, "SD1": 20.0,
                "RelDiff_MeanPct": 20.0, "RelDiff_P99Pct": 21.0,
            })
            self.assertIn("global_scaling", d_gain.flags)

            # 3. Spatial misalignment (SSIM drops, histogram BC stays high)
            d_mis = diagnose_pair_metrics({
                "SSIM": 0.65, "Pearson_r": 0.72, "BC": 0.99, "WJS": 0.95,
                "RelDiff_MeanPct": 15.0, "RelDiff_P99Pct": 40.0,
            })
            self.assertIn("misalignment", d_mis.flags)
            self.assertEqual(d_mis.severity, "alert")

            # 4. Over-smoothing / denoising
            d_sm = diagnose_pair_metrics({
                "SSIM": 0.93, "SSIM_P01": 0.89, "Pearson_r": 0.97,
                "LinSlope": 1.0, "LinIntercept": 0.0, "Mean1": 100.0, "SD1": 20.0,
                "Tenengrad_Ratio": 0.72, "NoiseSD_Ratio": 0.65,
                "RelDiff_MeanPct": 3.0, "RelDiff_P99Pct": 6.0,
            })
            self.assertIn("smoothing", d_sm.flags)

            # 5. Focal artefact (mean SSIM high, worst-1% SSIM_P01 drops sharply)
            d_foc = diagnose_pair_metrics({
                "SSIM": 0.96, "SSIM_P05": 0.91, "SSIM_P01": 0.62,
                "Pearson_r": 0.97, "LinSlope": 1.0, "LinIntercept": 0.0,
                "Mean1": 100.0, "SD1": 20.0,
                "RelDiff_MeanPct": 1.2, "RelDiff_P99Pct": 18.0,
            })
            self.assertIn("focal_artefact", d_foc.flags)
            self.assertEqual(d_foc.severity, "alert")

        def test_v72_traffic_light_summary_guards(self):
            # Guard 1: Correlated single-group RED (3 structural metrics RED -> only 1/2 groups flagged)
            pts_corr = {
                "SSIM": ShewhartPointResult("E4", -0.05, -3.5, False, [2], "RED"),
                "SSIM_P05": ShewhartPointResult("E4", -0.08, -3.2, False, [2], "RED"),
                "SSIM_P01": ShewhartPointResult("E4", -0.10, -3.1, False, [2], "RED"),
                "MSE": ShewhartPointResult("E4", 2.0, 0.4, False, [], "GREEN"),
            }
            ref_info = {
                "SSIM": (-0.01, True),
                "SSIM_P05": (-0.02, True),
                "SSIM_P01": (-0.03, True),
                "MSE": (2.0, True),
            }
            summ = summarize_exam_traffic_light("E4", pts_corr, ref_info, min_practical_pct=1.0)
            self.assertEqual(summ.overall_status, "RED")
            self.assertEqual(summ.n_red, 3)
            self.assertEqual(summ.groups_flagged, 1)
            self.assertEqual(summ.groups_total, 2)
            self.assertFalse(summ.low_effect_caution)

            # Guard 2: Low-variance false alarm (|z|=4.0 RED, but physical shift is only 0.2% < 1.0%)
            pts_tiny = {
                "SSIM": ShewhartPointResult("E5", math.log(0.998), -4.0, False, [2], "RED"),
                "MSE": ShewhartPointResult("E5", math.log(10.0), 0.1, False, [], "GREEN"),
            }
            ref_tiny = {
                "SSIM": (math.log(1.000), True),
                "MSE": (math.log(10.0), True),
            }
            summ_tiny = summarize_exam_traffic_light("E5", pts_tiny, ref_tiny, min_practical_pct=1.0)
            self.assertEqual(summ_tiny.overall_status, "RED")
            self.assertTrue(summ_tiny.low_effect_caution)
            self.assertIn("<1% shift", summ_tiny.verdict_text)

        def test_v72_find_worst_hotspot(self):
            # Plant a focal low-SSIM artefact at (22, 47) and a focal high-RelDiff artefact at (50, 15)
            ssim_map = np.full((64, 64), 0.98, dtype=np.float64)
            ssim_map[20:25, 45:50] = 0.45
            ssim_map[22, 47] = 0.20
            hs_min = find_worst_hotspot(ssim_map, mode="min", frac=0.01)
            self.assertIsNotNone(hs_min)
            self.assertEqual((hs_min["peak_r"], hs_min["peak_c"]), (22, 47))
            r0, r1, c0, c1 = hs_min["bbox"]
            self.assertTrue(r0 <= 22 < r1 and c0 <= 47 < c1)

            rel_map = np.full((64, 64), 0.5, dtype=np.float64)
            rel_map[48:53, 13:18] = 25.0
            rel_map[50, 15] = 42.0
            hs_max = find_worst_hotspot(rel_map, mode="max", frac=0.01)
            self.assertIsNotNone(hs_max)
            self.assertEqual((hs_max["peak_r"], hs_max["peak_c"]), (50, 15))
            r0, r1, c0, c1 = hs_max["bbox"]
            self.assertTrue(r0 <= 50 < r1 and c0 <= 15 < c1)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SelfTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    if "--selftest" in sys.argv:
        return run_selftest()

    missing_required = []
    if not HAVE_PYQT5:
        missing_required.append("PyQt5")
    if not HAVE_PYQTGRAPH:
        missing_required.append("pyqtgraph")
    if not HAVE_PYDICOM:
        missing_required.append("pydicom")
    if not HAVE_PIL:
        missing_required.append("Pillow")

    if missing_required:
        print("Missing required packages for the GUI:", ", ".join(missing_required))
        print("Install with:")
        print(
            "  python -m pip install numpy scipy PyQt5 pyqtgraph pydicom "
            "scikit-image Pillow tifffile"
        )
        print("Optional extras:")
        print("  python -m pip install SimpleITK brisque pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg pyjpegls")
        return 1

    app = QApplication(sys.argv)
    win = ImageComparisonTool()
    win.show()
    return int(app.exec_())


if __name__ == "__main__":
    sys.exit(main())
