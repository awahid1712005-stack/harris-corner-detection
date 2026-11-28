"""
Create the report figures from the saved experiment outputs.

Reads data/*.png and results/*.npy + results/metrics.csv, writes PDF figures
into figures/. Run after generate_data.py and run_experiments.py.

    python make_figures.py
"""

import os
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
RES = os.path.join(HERE, 'results')
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})


def save(fig, name):
    """Save each figure as PDF (for the report) and PNG (for quick viewing)."""
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    fig.savefig(os.path.join(FIG, name + '.png'))

DET_LABEL = {'shi_tomasi': 'Shi-Tomasi (min eig)',
             'harris': 'Harris (det - k tr^2)',
             'det_trace': 'det/trace'}


def load_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def load_csv():
    with open(os.path.join(RES, 'metrics.csv')) as f:
        return list(csv.DictReader(f))


def fig_test_images():
    names = [('synthetic_clean.png', '(a) synthetic, clean'),
             ('synthetic_noisy.png', '(b) synthetic, Gaussian noise std=0.02'),
             ('structured_brick.png', '(c) structured natural (brick)'),
             ('textured_coffee.png', '(d) textured/cluttered natural (coffee)')]
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.2))
    for a, (fn, title) in zip(ax, names):
        a.imshow(load_gray(os.path.join(DATA, fn)), cmap='gray')
        a.set_title(title, fontsize=8)
        a.axis('off')
    fig.tight_layout()
    save(fig, 'fig1_test_images')
    plt.close(fig)


def _resp_file(image, det):
    for fn in os.listdir(RES):
        if fn.startswith(f'{image}_{det}_bs5_ks3_a0.01') and fn.endswith('_resp.npy'):
            return os.path.join(RES, fn)
    raise FileNotFoundError(f'no response for {image} {det}')


def fig_response_maps(image='synthetic'):
    dets = ['shi_tomasi', 'harris', 'det_trace']
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.4))
    for a, det in zip(ax, dets):
        resp = np.load(_resp_file(image, det))
        lo, hi = resp.min(), resp.max()
        shown = (resp - lo) / (hi - lo) if hi > lo else resp
        im = a.imshow(shown, cmap='inferno')
        a.set_title(f'{DET_LABEL[det]}\nmin-max normalised to [0,1]', fontsize=8)
        a.axis('off')
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save(fig, f'fig2_response_maps_{image}')
    plt.close(fig)


def fig_overlays(image, figname, title_prefix):
    dets = ['shi_tomasi', 'harris', 'det_trace']
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.6))
    for a, det in zip(ax, dets):
        fn = [f for f in os.listdir(RES)
              if f.startswith(f'{image}_{det}_bs5_ks3_a0.01')
              and f.endswith('_overlay.png')][0]
        a.imshow(cv2.cvtColor(cv2.imread(os.path.join(RES, fn)),
                              cv2.COLOR_BGR2RGB))
        a.set_title(DET_LABEL[det], fontsize=8)
        a.axis('off')
    fig.suptitle(title_prefix, fontsize=9)
    fig.tight_layout()
    save(fig, figname)
    plt.close(fig)


def fig_sweeps(rows):
    # small lookup helper over the metrics CSV
    def get(xkey, xval, det, key):
        for r in rows:
            if r['image'] != 'synthetic' or r['detector'] != det:
                continue
            if r[xkey] != xval:
                continue
            v = r.get(key, '')
            return float(v) if v not in ('', None) else np.nan
        return np.nan

    specs = [
        ('Experiment 2: derivative support ksize (blockSize=5)',
         'ksize', ['3', '5', '7']),
        ('Experiment 3: integration support blockSize (ksize=3)',
         'blockSize', ['3', '5', '7', '9']),
        ('Experiment 4: threshold alpha',
         'alpha', ['0.01', '0.05', '0.1']),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (title, xkey, xvals) in zip(axes, specs):
        xs = np.arange(len(xvals))
        for det in ['shi_tomasi', 'harris', 'det_trace']:
            f1 = [get(xkey, v, det, 'f1') for v in xvals]
            n = [get(xkey, v, det, 'n_corners') for v in xvals]
            ax.plot(xs, f1, marker='o', label=DET_LABEL[det])
        ax.set_xticks(xs)
        ax.set_xticklabels(xvals)
        ax.set_xlabel(xkey)
        ax.set_ylabel('F1')
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title, fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, 'fig5_sweeps')
    plt.close(fig)

    # Harris k sweep
    fig, ax = plt.subplots(figsize=(4, 3))
    ks = ['0.02', '0.04', '0.06', '0.08']
    f1 = [get('k', v, 'harris', 'f1') for v in ks]
    cnt = [get('k', v, 'harris', 'n_corners') for v in ks]
    ax.plot(ks, f1, marker='o', color='tab:red', label='F1')
    ax.plot(ks, np.array(cnt) / max(cnt), marker='s', ls='--',
            color='tab:gray', label='corner count (scaled)')
    ax.set_xlabel('Harris k')
    ax.set_ylim(-0.05, 1.05)
    ax.set_title('Experiment 5: Harris sensitivity k', fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, 'fig6_harris_k')
    plt.close(fig)


def fig_noise(rows):
    dets = ['shi_tomasi', 'harris', 'det_trace']
    clean = {d: next(float(r['f1']) for r in rows
                     if r['image'] == 'synthetic' and r['detector'] == d
                     and r['blockSize'] == '5' and r['ksize'] == '3'
                     and r['alpha'] == '0.01' and r['k'] in ('0.04', ''))
             for d in dets}
    noisy = {d: next(float(r['f1']) for r in rows
                     if r['image'] == 'synthetic_noisy' and r['detector'] == d)
             for d in dets}
    x = np.arange(len(dets))
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(x - 0.18, [clean[d] for d in dets], 0.36, label='clean')
    ax.bar(x + 0.18, [noisy[d] for d in dets], 0.36, label='noisy (std=0.02)')
    ax.set_xticks(x)
    ax.set_xticklabels([DET_LABEL[d].split(' (')[0] for d in dets], fontsize=8)
    ax.set_ylabel('F1')
    ax.set_title('Experiment 6: noise sensitivity (synthetic)', fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    save(fig, 'fig7_noise')
    plt.close(fig)


def fig_runtime():
    imgs, ms, shapes = [], [], []
    with open(os.path.join(RES, 'runtime.csv')) as f:
        for r in csv.DictReader(f):
            imgs.append(r['image'])
            ms.append(float(r['median_ms_3detectors']))
            shapes.append(r['shape'])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(imgs, ms, color='tab:blue')
    for i, (m, s) in enumerate(zip(ms, shapes)):
        ax.text(i, m, f'{m:.1f} ms\n{s}', ha='center', va='bottom',
                fontsize=7)
    ax.set_ylabel('median ms (3 detectors)')
    ax.set_title('Runtime, median of 5 runs after 1 warm-up', fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    save(fig, 'fig8_runtime')
    plt.close(fig)


def fig_natural_overlays():
    """Baseline overlays on the two natural images (3 responses each), so the
    edge/texture false detections discussed in Part E are visible."""
    rows = [('structured', 'structured natural (brick)'),
            ('textured', 'textured/cluttered natural (coffee)')]
    dets = ['shi_tomasi', 'harris', 'det_trace']
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.4))
    for i, (image, title) in enumerate(rows):
        for j, det in enumerate(dets):
            fn = [f for f in os.listdir(RES)
                  if f.startswith(f'{image}_{det}_bs5_ks3_a0.01')
                  and f.endswith('_overlay.png')][0]
            axes[i, j].imshow(cv2.cvtColor(cv2.imread(os.path.join(RES, fn)),
                                           cv2.COLOR_BGR2RGB))
            axes[i, j].set_title(f'{title.split(" (")[0]} - {DET_LABEL[det]}',
                                 fontsize=7.5)
            axes[i, j].axis('off')
    fig.tight_layout()
    save(fig, 'fig9_natural_overlays')
    plt.close(fig)


def main():
    rows = load_csv()
    fig_test_images()
    fig_response_maps('synthetic')
    fig_response_maps('synthetic_noisy')
    fig_overlays('synthetic', 'fig3_overlays_synthetic',
                 'Baseline responses on synthetic (ksize=3, blockSize=5, '
                 'alpha=0.01, k=0.04, NMS 3x3)')
    fig_overlays('synthetic_noisy', 'fig4_overlays_synthetic_noisy',
                 'Baseline responses on noisy synthetic (std=0.02)')
    fig_sweeps(rows)
    fig_noise(rows)
    fig_natural_overlays()
    fig_runtime()
    print('figures written to', FIG)


if __name__ == '__main__':
    main()

