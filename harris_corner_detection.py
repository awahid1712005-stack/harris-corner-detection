"""
CS477 Assignment 2 - Harris Corner Detection
Shared functions for the three corner responses (Shi-Tomasi, Harris,
determinant/trace), thresholding, non-maximum suppression, overlay drawing
and synthetic-image evaluation.

OpenCV version: 5.0.0

Tensor-axis convention used throughout:
    response / eigenvalue / mask maps have shape (M, N) with axes
    (row = y, column = x); corner coordinate arrays are (K, 2) with columns
    (x, y), zero-based indexing.
"""

import cv2
import numpy as np

# Trace below this value is treated as numerically negligible when forming
# the determinant/trace response (report epsilon).
DET_TRACE_EPS = 1e-10


# ---------------------------------------------------------------------------
# Loading / image generation
# ---------------------------------------------------------------------------

def load_image(path):
    """Load an image as single-channel float32 in [0, 1] (grayscale)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img.astype(np.float32) / 255.0


def generate_synthetic_image(size=(300, 300)):
    """
    Synthetic test image: two white filled shapes on a black background, so
    the corner locations are known exactly.

    Contents
    --------
    - Rectangle with corners (30,30), (30,130), (130,30), (130,130)
      -> four corners, four straight edges, flat interior
    - Triangle with corners (220,40), (170,140), (270,140)
      -> three corners, three straight edges, flat interior
    - Large flat black regions separate the two shapes (>= 40 px apart).

    Shapes are filled (not outlines) so that each corner produces a single
    intensity step in both directions; thick outlines are avoided because a
    2 px outline gives two response peaks per corner (an inner and an outer
    radius), which would make the ground truth ambiguous.

    Returns float32 image with values in [0, 1].
    """
    h, w = size
    img = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (130, 130), 255, thickness=-1)
    tri = np.array([[220, 40], [170, 140], [270, 140]], dtype=np.int32)
    cv2.fillPoly(img, [tri], 255)
    return img.astype(np.float32) / 255.0


def add_gaussian_noise(img, std=0.02, seed=123):
    """
    Reproducible zero-mean Gaussian noise on [0, 1] intensities,
    clipped back to [0, 1]. Random seed is recorded by the caller.
    """
    rng = np.random.default_rng(seed)
    noisy = img + rng.normal(0.0, std, img.shape)
    return np.clip(noisy, 0.0, 1.0)


# ---------------------------------------------------------------------------
# The three responses (all OpenCV, uniform integration, Sobel derivatives)
# ---------------------------------------------------------------------------

def response_shi_tomasi(img, blockSize, ksize):
    """cv2.cornerMinEigenVal -> lambda_min(H) map, shape (M, N), >= 0."""
    return cv2.cornerMinEigenVal(img, blockSize, ksize)


def response_harris(img, blockSize, ksize, k=0.04):
    """cv2.cornerHarris -> det(H) - k*trace(H)^2 map, shape (M, N), can be < 0."""
    return cv2.cornerHarris(img, blockSize, ksize, k)


def response_det_trace(img, blockSize, ksize, eps=DET_TRACE_EPS):
    """
    cv2.cornerEigenValsAndVecs -> det(H)/trace(H) (Noble/Foerstner type).
    Output of cornerEigenValsAndVecs is (M, N, 6): lambda_a, lambda_b
    (unsorted), then the two eigenvectors. Vectorised array arithmetic only;
    response is set to 0 where trace <= eps.
    """
    eigs = cv2.cornerEigenValsAndVecs(img, blockSize, ksize)
    la = eigs[:, :, 0]
    lb = eigs[:, :, 1]
    det = la * lb
    trace = la + lb
    f = np.zeros_like(det)
    good = trace > eps
    f[good] = det[good] / trace[good]
    return f


# ---------------------------------------------------------------------------
# Thresholding
# ---------------------------------------------------------------------------

def threshold_response(resp, alpha, positive_only=False):
    """
    Relative threshold  T = alpha * max(f).
    For Harris, only positive responses are retained; if the (positive-part)
    maximum is non-positive, no corners are returned (T = 0 and an empty
    candidate mask is produced by the caller).
    Returns (T, max_used) so the caller can detect the "no corners" case.
    """
    r = np.maximum(resp, 0.0) if positive_only else resp
    max_used = float(r.max()) if r.size else 0.0
    if max_used <= 0.0:
        return 0.0, max_used
    return alpha * max_used, max_used


# ---------------------------------------------------------------------------
# Non-maximum suppression (deterministic, plateau rule stated in README/report)
# ---------------------------------------------------------------------------

def nms_local_maxima(response, candidate_mask):
    """
    3 x 3 spatial local-maximum suppression of a thresholded response map.

    Rule
    ----
    1. A pixel is a 3x3 local maximum if response == cv2.dilate(response)
       with a 3x3 kernel (i.e. its value is >= all 8 neighbours) AND it is
       in the threshold mask.
    2. Equal-response plateaus: the surviving pixels are grouped with
       8-connected components; inside each group only the pixel with the
       largest response is kept, ties broken by smallest (y, x)
       (top-most, then left-most). This makes the output sparse and fully
       deterministic.

    Returns a boolean map of final corner pixels, shape (M, N).
    """
    kernel = np.ones((3, 3), dtype=np.uint8)
    is_max = (response == cv2.dilate(response, kernel)) & candidate_mask
    if not is_max.any():
        return np.zeros(response.shape, dtype=bool)

    num, labels = cv2.connectedComponents(
        is_max.astype(np.uint8), connectivity=8)

    # Vectorised plateau resolution: for every surviving local-maximum pixel
    # sort by (component label, value desc, y asc, x asc) once and keep the
    # first pixel of each component. Equivalent to the "largest response in
    # the plateau, ties broken top-most then left-most" rule, but O(P log P)
    # instead of one full-image scan per component.
    ys, xs = np.where(is_max)
    vals = response[ys, xs]
    labs = labels[ys, xs]
    order = np.lexsort((xs, ys, -vals, labs))
    labs_sorted = labs[order]
    first = np.ones(labs_sorted.size, dtype=bool)
    first[1:] = labs_sorted[1:] != labs_sorted[:-1]
    chosen = order[first]

    keep = np.zeros(response.shape, dtype=bool)
    keep[ys[chosen], xs[chosen]] = True
    return keep


def support_margin(ksize, blockSize):
    """
    Border-exclusion margin: a detection is kept only if the full support
    of the derivative step (Sobel, ksize//2 per side), the integration step
    (blockSize//2 per side) and the 3x3 NMS neighbourhood (1 px) fits inside
    the image: margin = ksize//2 + blockSize//2 + 1.
    """
    return ksize // 2 + blockSize // 2 + 1


def extract_corners(local_max_mask, margin):
    """
    Coordinate extraction: boolean (M, N) mask -> (K, 2) int array of
    (x, y) coordinates, zero-based, excluding anything within `margin`
    pixels of the image boundary.
    """
    h, w = local_max_mask.shape
    ys, xs = np.where(local_max_mask)
    keep = (xs >= margin) & (xs < w - margin) & (ys >= margin) & (ys < h - margin)
    xs, ys = xs[keep], ys[keep]
    order = np.lexsort((xs, ys))          # row-major, deterministic
    return np.stack([xs[order], ys[order]], axis=1).astype(np.int32)


# ---------------------------------------------------------------------------
# Full detection pipeline (response -> threshold -> NMS -> coordinates)
# ---------------------------------------------------------------------------

def detect(img, detector, blockSize, ksize, k=0.04, alpha=0.01):
    """
    Runs one detector end to end on a float32 [0,1] image.

    detector: 'shi_tomasi' | 'harris' | 'det_trace'
    Returns a dict with:
        response (M, N) float32   threshold T (float)
        candidate mask (M, N) bool final corner mask (M, N) bool
        corners (K, 2) int32 (x, y) margin (int)
    """
    if detector == 'shi_tomasi':
        resp = response_shi_tomasi(img, blockSize, ksize)
        pos_only = False
    elif detector == 'harris':
        resp = response_harris(img, blockSize, ksize, k=k)
        pos_only = True
    elif detector == 'det_trace':
        resp = response_det_trace(img, blockSize, ksize)
        pos_only = False
    else:
        raise ValueError(f"unknown detector: {detector}")

    T, max_used = threshold_response(resp, alpha, positive_only=pos_only)
    if max_used <= 0.0:
        cand = np.zeros(resp.shape, dtype=bool)
    else:
        cand = resp > T

    final_mask = nms_local_maxima(resp, cand)
    margin = support_margin(ksize, blockSize)
    corners = extract_corners(final_mask, margin)

    return {'detector': detector, 'response': resp, 'T': T,
            'candidate_mask': cand, 'final_mask': final_mask,
            'corners': corners, 'margin': margin,
            'blockSize': blockSize, 'ksize': ksize, 'k': k, 'alpha': alpha}


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def normalize_for_display(resp):
    """Min-max normalisation of a response map to [0, 1] for display."""
    lo, hi = float(resp.min()), float(resp.max())
    if hi - lo < 1e-12:
        return np.zeros_like(resp)
    return (resp - lo) / (hi - lo)


def overlay_corners(img_gray, corners, color=(0, 255, 0), radius=3):
    """Draw detected corners (K x 2, x y) on a grayscale image."""
    img_u8 = (np.clip(img_gray, 0, 1) * 255).astype(np.uint8) \
        if img_gray.dtype != np.uint8 else img_gray
    vis = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    for x, y in corners:
        cv2.circle(vis, (int(x), int(y)), radius, color, 1, cv2.LINE_AA)
    return vis


def label_overlay(img_gray, corners, title_lines, radius=3):
    """Overlay + a caption block (response, ksize, blockSize, alpha, T, NMS, k)."""
    vis = overlay_corners(img_gray, corners, radius=radius)
    y = 14
    for line in title_lines:
        cv2.putText(vis, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (255, 255, 255), 1, cv2.LINE_AA)
        y += 13
    return vis


# ---------------------------------------------------------------------------
# Evaluation on the synthetic image
# ---------------------------------------------------------------------------

def evaluate_synthetic(corners, ground_truth, tol=3.0, margin=0,
                       image_shape=None):
    """
    Precision / recall / F1 / mean localisation error against known corners.
    Matching is one-to-one within `tol` pixels Euclidean distance: candidate
    pairs are sorted by distance and consumed shortest-first, so the pairing
    is deterministic. Unmatched detections are false positives, unmatched
    ground-truth points are false negatives. Ground truth inside the declared
    evaluation border (`margin` px) is excluded from the evaluation.
    """
    if image_shape is None:
        raise ValueError("image_shape=(h, w) is required")
    h, w = image_shape

    gt_eval = [g for g in ground_truth
               if not (g[0] < margin or g[0] >= w - margin or
                       g[1] < margin or g[1] >= h - margin)]

    pairs = []
    for gi, (gx, gy) in enumerate(gt_eval):
        for dj, (dx, dy) in enumerate(corners):
            d = float(np.hypot(gx - dx, gy - dy))
            if d <= tol:
                pairs.append((round(d, 6), gi, dj))
    pairs.sort()

    used_gt, used_det, dists = set(), set(), []
    for d, gi, dj in pairs:
        if gi in used_gt or dj in used_det:
            continue
        used_gt.add(gi)
        used_det.add(dj)
        dists.append(d)

    tp = len(dists)
    fp = len(corners) - len(used_det)
    fn = len(gt_eval) - len(used_gt)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) \
        if (precision + recall) else 0.0
    mle = float(np.mean(dists)) if dists else float('nan')

    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision,
            'recall': recall, 'f1': f1, 'mean_loc_error': mle,
            'n_gt_eval': len(gt_eval)}
