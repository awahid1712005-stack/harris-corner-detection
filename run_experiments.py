"""
CS477 Assignment 2 - experiment runner (Parts C, D, E).

Runs the three corner responses (Shi-Tomasi, classical Harris,
determinant/trace) through the common OpenCV pipeline:

    response -> T = alpha * max(f) -> 3x3 dilate NMS -> border exclusion

and executes every required controlled experiment:

    * response comparison : 3 responses x 3 clean images (baseline params)
    * derivative support  : ksize in {3, 5, 7}        (blockSize = 5)
    * integration support : blockSize in {3, 5, 7, 9} (ksize = 3)
    * threshold           : alpha in {0.01, 0.05, 0.10}
    * Harris sensitivity  : k in {0.02, 0.04, 0.06, 0.08}
    * noise sensitivity   : clean vs noisy synthetic, all three responses
    * runtime             : 1 warm-up + median of 5 timed pipeline runs

Outputs (in results/):
    <image>_<detector>_resp_<tag>.npy    M x N dense response map
    <image>_<detector>_mask_<tag>.png    M x N threshold candidate mask
    <image>_<detector>_overlay_<tag>.png labelled corner overlay
    <image>_<detector>_corners_<tag>.txt K x 2 corner coordinates (x y)
    metrics.csv, run_config.json

Entry point (configurable):
    python run_experiments.py --alpha 0.01 --ksize 3 --blockSize 5 --k 0.04
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import cv2

from harris_corner_detection import (
    load_image, detect, overlay_corners, label_overlay,
    normalize_for_display, evaluate_synthetic, DET_TRACE_EPS,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
RESULTS = os.path.join(HERE, 'results')

# Ground-truth corners of the synthetic image (x, y), well separated.
GT_SYNTH = [
    (30, 30), (30, 130), (130, 30), (130, 130),   # rectangle
    (220, 40), (170, 140), (270, 140),            # triangle
]

NMS_DESC = '3x3 dilate local-max, plateau->top-left max, 8-conn'

IMAGES = {
    'synthetic': 'synthetic_clean.png',
    'synthetic_noisy': 'synthetic_noisy.png',
    'structured': 'structured_brick.png',
    'textured': 'textured_coffee.png',
}

DETECTORS = ['shi_tomasi', 'harris', 'det_trace']


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def tag_for(det, bs, ks, alpha, k):
    """Filesystem tag that carries every figure-labelling parameter."""
    return (f'{det}_bs{bs}_ks{ks}_a{alpha:g}'
            + (f'_k{k:g}' if det == 'harris' else ''))


def save_outputs(name, tag, img, res, gt=None):
    """Save response map, candidate mask, corner list and labelled overlay."""
    np.save(os.path.join(RESULTS, f'{name}_{tag}_resp.npy'), res['response'])
    cv2.imwrite(os.path.join(RESULTS, f'{name}_{tag}_mask.png'),
                res['candidate_mask'].astype(np.uint8) * 255)
    np.savetxt(os.path.join(RESULTS, f'{name}_{tag}_corners.txt'),
               res['corners'], fmt='%d', header='x y', comments='')

    T = res['T']
    T_txt = f'{T:.3e}' if T > 0 else 'none'
    lines = [
        f'{name} | {res["detector"]}',
        f'ksize={res["ksize"]} blockSize={res["blockSize"]}'
        + (f' k={res["k"]:g}' if res['detector'] == 'harris' else ''),
        f'alpha={res["alpha"]:g} T={T_txt} NMS={NMS_DESC}',
        f'corners={len(res["corners"])} (green circle), margin={res["margin"]}px',
    ]
    vis = label_overlay(img, res['corners'], lines)
    cv2.imwrite(os.path.join(RESULTS, f'{name}_{tag}_overlay.png'), vis)
    return vis


def metric_row(name, res, gt, img_shape, experiment):
    """One metrics.csv row for a detection run on the synthetic image."""
    if gt is None:
        ev = None
    else:
        ev = evaluate_synthetic(res['corners'], gt, tol=3.0,
                                margin=res['margin'], image_shape=img_shape)
    row = {
        'experiment': experiment,
        'image': name, 'detector': res['detector'],
        'ksize': res['ksize'], 'blockSize': res['blockSize'],
        'k': res['k'] if res['detector'] == 'harris' else '',
        'alpha': res['alpha'], 'T': res['T'], 'margin_px': res['margin'],
        'n_corners': len(res['corners']),
    }
    if ev is not None:
        row.update({'tp': ev['tp'], 'fp': ev['fp'], 'fn': ev['fn'],
                    'precision': round(ev['precision'], 4),
                    'recall': round(ev['recall'], 4),
                    'f1': round(ev['f1'], 4),
                    'mean_loc_err_px': (round(ev['mean_loc_error'], 3)
                                        if ev['mean_loc_error'] == ev['mean_loc_error']
                                        else 'nan')})
    return row


def run_one(img, name, det, bs, ks, alpha, k, experiment='', gt=None,
            save=True):
    """Full pipeline for one (image, detector, parameters) combination."""
    res = detect(img, det, blockSize=bs, ksize=ks, k=k, alpha=alpha)
    tag = tag_for(det, bs, ks, alpha, k)
    if save:
        save_outputs(name, tag, img, res)
    return res, metric_row(name, res, gt, img.shape, experiment)


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------

def time_pipeline(img, bs, ks, alpha, k, n_runs=5, n_warmup=1):
    """
    Median wall-clock time of the FULL detection pipeline
    (response + threshold + NMS + coordinate extraction), excluding disk I/O
    and plotting. Each detector call recomputes its own gradients/tensor
    internally inside OpenCV - nothing is shared or cached between runs or
    between detectors (stated in the report).
    """
    for _ in range(n_warmup):
        for det in DETECTORS:
            detect(img, det, blockSize=bs, ksize=ks, k=k, alpha=alpha)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for det in DETECTORS:
            detect(img, det, blockSize=bs, ksize=ks, k=k, alpha=alpha)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1000.0  # ms for all three detectors


def main():
    ap = argparse.ArgumentParser(description='Harris corner detection experiments')
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--ksize', type=int, default=3)
    ap.add_argument('--blockSize', type=int, default=5)
    ap.add_argument('--k', type=float, default=0.04)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    rows = []

    # load all images as float32 [0,1] grey
    imgs = {n: load_image(os.path.join(DATA, f)) for n, f in IMAGES.items()}

    # ------------------------------------------------------------------
    # Experiment 1 - response comparison: 3 responses, 3 clean images
    # ------------------------------------------------------------------
    print('== Experiment 1: response comparison (baseline) ==')
    for name in ('synthetic', 'structured', 'textured'):
        gt = GT_SYNTH if name == 'synthetic' else None
        for det in DETECTORS:
            res, row = run_one(imgs[name], name, det, args.blockSize,
                               args.ksize, args.alpha, args.k,
                               experiment='E1_response_comparison', gt=gt)
            rows.append(row)
            print(f'  {name:12s} {det:11s} corners={row["n_corners"]:5d} '
                  f'T={row["T"]:.4g}' +
                  (f' P={row["precision"]:.3f} R={row["recall"]:.3f} '
                   f'F1={row["f1"]:.3f}' if gt else ''))

    # ------------------------------------------------------------------
    # Experiment 2 - derivative support sweep, ksize in {3,5,7}
    # ------------------------------------------------------------------
    print('== Experiment 2: ksize sweep (blockSize = 5) ==')
    for ks in (3, 5, 7):
        for det in DETECTORS:
            res, row = run_one(imgs['synthetic'], 'synthetic', det,
                               args.blockSize, ks, args.alpha, args.k,
                               experiment='E2_ksize', gt=GT_SYNTH)
            rows.append(row)
            print(f'  ksize={ks} {det:11s} corners={row["n_corners"]:4d} '
                  f'F1={row["f1"]:.3f}')

    # ------------------------------------------------------------------
    # Experiment 3 - integration support sweep, blockSize in {3,5,7,9}
    # ------------------------------------------------------------------
    print('== Experiment 3: blockSize sweep (ksize = 3) ==')
    for bs in (3, 5, 7, 9):
        for det in DETECTORS:
            res, row = run_one(imgs['synthetic'], 'synthetic', det, bs,
                               args.ksize, args.alpha, args.k,
                               experiment='E3_blockSize', gt=GT_SYNTH)
            rows.append(row)
            print(f'  blockSize={bs} {det:11s} corners={row["n_corners"]:4d} '
                  f'F1={row["f1"]:.3f}')

    # ------------------------------------------------------------------
    # Experiment 4 - threshold sweep, alpha in {0.01, 0.05, 0.10}
    # ------------------------------------------------------------------
    print('== Experiment 4: alpha sweep ==')
    for alpha in (0.01, 0.05, 0.10):
        for det in DETECTORS:
            res, row = run_one(imgs['synthetic'], 'synthetic', det,
                               args.blockSize, args.ksize, alpha, args.k,
                               experiment='E4_alpha', gt=GT_SYNTH)
            rows.append(row)
            print(f'  alpha={alpha:g} {det:11s} corners={row["n_corners"]:4d} '
                  f'F1={row["f1"]:.3f}')

    # ------------------------------------------------------------------
    # Experiment 5 - Harris k sweep (classical Harris only)
    # ------------------------------------------------------------------
    print('== Experiment 5: Harris k sweep ==')
    for k in (0.02, 0.04, 0.06, 0.08):
        res, row = run_one(imgs['synthetic'], 'synthetic', 'harris',
                           args.blockSize, args.ksize, args.alpha, k,
                           experiment='E5_harris_k', gt=GT_SYNTH)
        rows.append(row)
        print(f'  k={k:g} corners={row["n_corners"]:4d} F1={row["f1"]:.3f}')

    # ------------------------------------------------------------------
    # Experiment 6 - noise sensitivity, clean vs noisy synthetic
    # ------------------------------------------------------------------
    print('== Experiment 6: clean vs noisy synthetic ==')
    for name in ('synthetic', 'synthetic_noisy'):
        for det in DETECTORS:
            res, row = run_one(imgs[name], name, det, args.blockSize,
                               args.ksize, args.alpha, args.k,
                               experiment='E6_noise', gt=GT_SYNTH)
            rows.append(row)
            print(f'  {name:15s} {det:11s} corners={row["n_corners"]:4d} '
                  f'F1={row["f1"]:.3f}')

    # ------------------------------------------------------------------
    # Experiment 7 - runtime (median of 5 after warm-up), all images
    # ------------------------------------------------------------------
    print('== Experiment 7: runtime ==')
    runtime_rows = []
    for name, img in imgs.items():
        ms = time_pipeline(img, args.blockSize, args.ksize, args.alpha, args.k)
        runtime_rows.append({'image': name,
                             'shape': f'{img.shape[1]}x{img.shape[0]}',
                             'median_ms_3detectors': round(ms, 2)})
        print(f'  {name:15s} {ms:8.2f} ms (all 3 detectors, median of 5)')

    # ------------------------------------------------------------------
    # save CSV + config
    # ------------------------------------------------------------------
    keys = ['experiment', 'image', 'detector', 'ksize', 'blockSize', 'k',
            'alpha', 'T', 'margin_px', 'n_corners', 'tp', 'fp', 'fn',
            'precision', 'recall', 'f1', 'mean_loc_err_px']
    with open(os.path.join(RESULTS, 'metrics.csv'), 'w', encoding='utf-8') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(str(r.get(k, '')) for k in keys) + '\n')

    with open(os.path.join(RESULTS, 'runtime.csv'), 'w', encoding='utf-8') as f:
        f.write('image,shape,median_ms_3detectors\n')
        for r in runtime_rows:
            f.write(f'{r["image"]},{r["shape"]},{r["median_ms_3detectors"]}\n')

    config = {
        'opencv_version': cv2.__version__,
        'baseline': {'ksize': args.ksize, 'blockSize': args.blockSize,
                     'k': args.k, 'alpha': args.alpha,
                     'NMS': '3x3 dilate local-max, plateau rule: keep '
                            'top-most/left-most pixel of equal-response '
                            'group (8-connected)',
                     'border': 'exclude detections with margin = '
                               'ksize//2 + blockSize//2 + 1 px'},
        'det_trace_epsilon': DET_TRACE_EPS,
        'noise': {'distribution': 'zero-mean Gaussian', 'std': 0.02,
                  'clip': '[0,1]', 'seed': 123},
        'matching': {'tolerance_px': 3.0, 'rule': 'one-to-one, shortest-first'},
        'timing': {'warmup_runs': 1, 'timed_runs': 5, 'statistic': 'median',
                   'includes': 'response+threshold+NMS+coordinates per '
                               'detector, gradients NOT shared between '
                               'detectors (OpenCV recomputes internally)'},
        'n_images_loaded': len(imgs),
        'n_metric_rows': len(rows),
    }
    with open(os.path.join(RESULTS, 'run_config.json'), 'w',
              encoding='utf-8') as f:
        json.dump(config, f, indent=2)

    print(f'\nSaved metrics.csv, runtime.csv, run_config.json and all '
          f'overlays/masks/responses to {RESULTS}')


if __name__ == '__main__':
    main()
