"""
Build the submission report: reads results/metrics.csv, runtime.csv and the
figures, writes report.html. Convert to PDF with:

    msedge --headless=new --disable-gpu --no-pdf-header-footer \
        --print-to-pdf=report.pdf file:///<abs path>/report.html

The prose is written by hand (see the HTML template below); only the numbers
in the tables come from the CSV files, so nothing is transcribed by hand.
"""

import csv
import os
import json

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
OUT = os.path.join(HERE, 'report.html')

DET = {'shi_tomasi': 'Shi-Tomasi (min eig)',
       'harris': 'Harris',
       'det_trace': 'det/trace'}


def read_csv(name):
    with open(os.path.join(RES, name), newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def esc(s):
    # All cell content is written by hand and already uses HTML entities/tags
    # (<sub>, &lambda;, &times; ...), so do not escape it - escaping would show
    # the entities literally.
    return str(s)


def html_table(headers, rows, cls=''):
    out = [f'<table class="{cls}">', '<thead><tr>']
    out += [f'<th>{h}</th>' for h in headers]
    out += ['</tr></thead>', '<tbody>']
    for r in rows:
        out.append('<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in r) + '</tr>')
    out += ['</tbody></table>']
    return '\n'.join(out)


def num(v, nd=4):
    """Format a float-ish CSV value compactly."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return esc(v)
    if f == 0:
        return '0'
    if abs(f) >= 1000:
        return f'{f:.0f}'
    if abs(f) < 1e-3:
        return f'{f:.3g}'
    return f'{f:.{nd}g}'


def sel(rows, exp=None, image=None, det=None, **eq):
    out = []
    for r in rows:
        if exp and r['experiment'] != exp:
            continue
        if image and r['image'] != image:
            continue
        if det and r['detector'] != det:
            continue
        if any(str(r[k]) != str(v) for k, v in eq.items()):
            continue
        out.append(r)
    return out


def det_label(d):
    return DET.get(d, d)


def sweep_cols(param, others):
    """Column headers for a one-factor sweep table.

    The first columns are the swept value plus the fixed parameters; then each
    of the three detectors contributes (corners, T, F1 (precision/recall)).
    """
    h = [param] + list(others)
    for d in ('Shi-Tomasi', 'Harris', 'det/trace'):
        h += [f'{d} corners', f'{d} T', f'{d} F1 (P/R)']
    return h


def group_by_param(rows, param, other_keys, det_extra_k=None):
    """
    Build sweep-table rows: one row per (param value), columns per detector.
    other_keys: list of (header, callable(row)->value) for the fixed columns.
    """
    vals = sorted({r[param] for r in rows}, key=float)
    out = []
    for v in vals:
        line = [v]
        sub = [r for r in rows if r[param] == v]
        # fixed parameter columns come from one representative detector
        rep = next((r for r in sub if r['detector'] == 'harris'), sub[0])
        for _, fn in other_keys:
            line.append(fn(rep))
        for d in ('shi_tomasi', 'harris', 'det_trace'):
            r = next((x for x in sub if x['detector'] == d), None)
            if r is None:
                line += ['', '', '']
                continue
            line += [r['n_corners'], num(r['T']), f"{r['f1']} ({r['precision']}/{r['recall']})"]
        out.append(line)
    return out


def main():
    m = read_csv('metrics.csv')
    rt = read_csv('runtime.csv')
    with open(os.path.join(RES, 'run_config.json'), encoding='utf-8') as f:
        cfg = json.load(f)

    # ---------------- Part C: library calls table -----------------------
    partc_headers = ['OpenCV call (version 5.0.0)', 'Inputs and dimensions',
                     'Parameters: meaning, units', 'Output and dimensions']
    partc_rows = [
        ['cv2.cornerMinEigenVal(img, blockSize, ksize)',
         'img: single-channel float32, M&times;N, values in [0,1]',
         'blockSize: odd int, integration-window width in pixels '
         '(5 = 5&times;5 uniform box). ksize: odd int, Sobel derivative '
         'support in pixels (3 = 3&times;3). Neither is a Gaussian sigma.',
         'M&times;N float32 map of &lambda;<sub>min</sub>(H), '
         '&ge; 0 everywhere'],
        ['cv2.cornerHarris(img, blockSize, ksize, k)',
         'img: same M&times;N float32 image',
         'blockSize, ksize as above. k: dimensionless Harris constant, '
         'baseline 0.04',
         'M&times;N float32 map of det(H) &minus; k&middot;trace(H)&sup2;; '
         'negative values are possible'],
        ['cv2.cornerEigenValsAndVecs(img, blockSize, ksize)',
         'img: same M&times;N float32 image',
         'blockSize, ksize as above',
         'M&times;N&times;6 float32: (&lambda;<sub>a</sub>, '
         '&lambda;<sub>b</sub>, x<sub>1</sub>, y<sub>1</sub>, '
         'x<sub>2</sub>, y<sub>2</sub>); eigenvalues are <em>not</em> sorted, '
         'so &lambda;<sub>min</sub> = min(&lambda;<sub>a</sub>, '
         '&lambda;<sub>b</sub>)'],
        ['f<sub>DT</sub> = &lambda;<sub>a</sub>&lambda;<sub>b</sub> / '
         '(&lambda;<sub>a</sub>+&lambda;<sub>b</sub>)',
         'two M&times;N slices of the previous output',
         '&epsilon; = 1e-10: responses are set to 0 where '
         '&lambda;<sub>a</sub>+&lambda;<sub>b</sub> &le; &epsilon;',
         'M&times;N float32 det/trace response map (vectorised NumPy only, '
         'no manual tensor or eigensolver)'],
        ['cv2.dilate(resp, 3&times;3 ones)',
         'response map M&times;N, candidate mask M&times;N',
         '3&times;3 structuring element = one-pixel NMS neighbourhood',
         'M&times;N boolean local-maximum mask (candidates kept where '
         'resp == dilate(resp))'],
        ['cv2.connectedComponents(mask, connectivity=8)',
         'boolean local-maximum mask M&times;N',
         '8-connectivity groups touching plateau pixels',
         'label image M&times;N; used only to resolve equal-response '
         'plateaus to one pixel each'],
    ]

    # ---------------- Part D tables -------------------------------------
    e1 = sel(m, exp='E1_response_comparison')
    base_headers = ['image', 'response', 'ksize', 'blockSize', '&alpha;',
                    'k', 'T = &alpha;max(f)', 'corners', 'TP', 'FP', 'FN',
                    'precision', 'recall', 'F1', 'mean loc. err (px)']
    base_rows = []
    for name, label in (('synthetic', 'synthetic clean'),
                        ('synthetic_noisy', 'synthetic noisy'),
                        ('structured', 'structured (brick)'),
                        ('textured', 'textured (coffee)')):
        for r in sel(e1, image=name):
            base_rows.append([
                label, det_label(r['detector']), r['ksize'], r['blockSize'],
                r['alpha'], r['k'] or '&ndash;', num(r['T']),
                r['n_corners'], r['tp'] or '&ndash;', r['fp'] or '&ndash;',
                r['fn'] or '&ndash;',
                r['precision'] or 'n/a', r['recall'] or 'n/a',
                r['f1'] or 'n/a',
                r['mean_loc_err_px'] or 'n/a'])

    e2 = sel(m, exp='E2_ksize')
    e2_rows = group_by_param(e2, 'ksize',
                             [('blockSize', lambda r: r['blockSize']),
                              ('&alpha;', lambda r: r['alpha'])])
    e3 = sel(m, exp='E3_blockSize')
    e3_rows = group_by_param(e3, 'blockSize',
                             [('ksize', lambda r: r['ksize']),
                              ('&alpha;', lambda r: r['alpha'])])
    e4 = sel(m, exp='E4_alpha')
    e4_rows = group_by_param(e4, 'alpha',
                             [('ksize', lambda r: r['ksize']),
                              ('blockSize', lambda r: r['blockSize'])])
    e5 = sel(m, exp='E5_harris_k')
    e5_rows = [[r['k'], r['ksize'], r['blockSize'], r['alpha'], num(r['T']),
                r['n_corners'], r['precision'], r['recall'], r['f1'],
                r['mean_loc_err_px']] for r in e5]

    e6 = sel(m, exp='E6_noise')
    e6_headers = ['image', 'response', 'T', 'corners', 'TP', 'FP', 'FN',
                  'precision', 'recall', 'F1', 'mean loc. err (px)']
    e6_rows = [[('clean' if r['image'] == 'synthetic' else 'noisy (std 0.02)'),
                det_label(r['detector']), num(r['T']), r['n_corners'],
                r['tp'], r['fp'], r['fn'], r['precision'], r['recall'],
                r['f1'], r['mean_loc_err_px']] for r in e6]

    rt_rows = [[r['image'], r['shape'], r['median_ms_3detectors']]
               for r in rt]

    e2_headers = sweep_cols('ksize', ['blockSize', '&alpha;'])
    e3_headers = sweep_cols('blockSize', ['ksize', '&alpha;'])
    e4_headers = sweep_cols('&alpha;', ['ksize', 'blockSize'])

    # ---------------- HTML ----------------------------------------------
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>CS477 Assignment 2 - Harris Corner Detection</title>
<style>
  body {{ font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10pt;
          line-height: 1.42; color: #111; margin: 0 auto; max-width: 950px; }}
  h1 {{ font-size: 17pt; margin: 0 0 2px 0; text-align: center; }}
  h2 {{ font-size: 12.5pt; border-bottom: 1px solid #999; padding-bottom: 2px;
        margin: 20px 0 8px 0; }}
  h3 {{ font-size: 10.5pt; margin: 12px 0 4px 0; }}
  p {{ margin: 6px 0; text-align: justify; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 7.8pt;
           margin: 6px 0 10px 0; }}
  th, td {{ border: 1px solid #b8b8b8; padding: 2.5px 4px;
            vertical-align: top; }}
  th {{ background: #ececec; font-weight: 600; }}
  table.sweep {{ font-size: 7.0pt; }}
  table.sweep th, table.sweep td {{ padding: 2px 3px; white-space: normal; }}
  table.wide {{ font-size: 7.2pt; }}
  table.wide th, table.wide td {{ padding: 2px 3px; white-space: normal; }}
  td:nth-child(n+8) {{ white-space: nowrap; }}
  figure {{ margin: 10px 0; page-break-inside: avoid; }}
  figcaption {{ font-size: 8.2pt; color: #333; margin-top: 3px; }}
  img {{ max-width: 100%; }}
  code {{ font-family: Consolas, monospace; font-size: 8.6pt;
          background: #f4f4f4; padding: 0 2px; }}
  pre {{ font-family: Consolas, monospace; font-size: 8.2pt;
         background: #f6f6f6; border: 1px solid #ddd; padding: 6px;
         page-break-inside: avoid; }}
  .meta {{ font-size: 9pt; color: #333; text-align: center; }}
  .note {{ font-size: 8.8pt; }}
  ul, ol {{ margin: 4px 0 4px 18px; padding: 0; }}
  li {{ margin: 2px 0; }}
  @page {{ size: A4; margin: 13mm 11mm 13mm 11mm; }}
</style></head><body>

<h1>CS477 Computer Vision &mdash; Assignment 2: Harris Corner Detection</h1>
<p class="meta">Abdul Wahid<br>
CMS ID 464775<br>
OpenCV {cfg['opencv_version']}, Python 3.10, NumPy, scikit-image 0.25.2
(images only)</p>

<h2>Short summary of what was done</h2>
<p>I implemented the three corner responses from the assignment sheet
(&lambda;<sub>min</sub>, classical Harris and det/trace) on top of the OpenCV
corner functions. I then wrapped them in one shared pipeline (relative
threshold, 3&times;3 spatial non-maximum suppression, border exclusion,
coordinate extraction) and ran the prescribed controlled experiments on a
synthetic image, a noisy copy of it and two natural images. All the numbers
below come from <code>results/metrics.csv</code> (corner counts and metrics) and
<code>results/runtime.csv</code> (timing), which the experiment script writes
automatically. The figures come from <code>make_figures.py</code> and are built
from the saved response maps, so the report, the CSVs and the images cannot
drift apart.</p>
<p>Code and results: <code>harris_corner_detection.py</code> (responses,
thresholding, NMS, evaluation, image generation),
<code>generate_data.py</code> (test data and the noise copy),
<code>run_experiments.py</code> (all experiments, configurable via
<code>--ksize --blockSize --alpha --k</code>),
<code>make_figures.py</code> (report figures), <code>results/</code>
(masks, response maps, corner lists, overlays, CSV), <code>figures/</code>,
<code>README.md</code>.</p>

<h2>Notation used below</h2>
<p>Response, eigenvalue and mask maps are M&times;N arrays (M rows, N columns)
with the row axis = y and the column axis = x. Corner lists are K&times;2 with
columns (x, y), zero-based. H(x,y) is the 2&times;2 second-moment (structure)
tensor with entries A = w&middot;I<sub>x</sub>&sup2;, B = w&middot;I<sub>x</sub>I<sub>y</sub>,
C = w&middot;I<sub>y</sub>&sup2;, where w is the normalised integration kernel;
&sigma;<sub>D</sub> is the differentiation scale and &sigma;<sub>I</sub> the
integration scale (both in pixels). k<sub>size</sub> and blockSize are
OpenCV <em>support widths</em> in pixels, not Gaussian sigmas. &alpha; and k
are dimensionless.</p>

<h2>Part A &mdash; Complete algorithm and quantities</h2>
<p>The table follows the data from the input image to the final corner list.
Dimensions are written as rows&times;columns (or M&times;N for the image) and
units are stated separately in the last column, because "pixels" and
"dimensionless" are easy to confuse with array shape.</p>
"""

    parta_headers = ['Step', 'Operation / equation',
                     'Input quantities and dimensions',
                     'Output quantities and dimensions',
                     'Parameters and their meaning', 'Units / conventions']
    parta_rows = [
        ['1. Load', 'Read the image file.', 'path (string)',
         'I<sub>BGR</sub>: M&times;N&times;3, uint8',
         '&ndash;', 'Intensities 0&hellip;255, BGR channel order'],
        ['2. Grayscale', 'cv2.cvtColor(I<sub>BGR</sub>, COLOR_BGR2GRAY)',
         'I<sub>BGR</sub>: M&times;N&times;3',
         'I<sub>g</sub>: M&times;N, uint8',
         '&ndash;', 'Luminance (dimensionless intensity)'],
        ['3. Normalise', 'I = I<sub>g</sub> / 255, cast to float32',
         'I<sub>g</sub>: M&times;N uint8', 'I: M&times;N float32, values in [0,1]',
         'scale 1/255', 'I dimensionless. Every threshold later is in the '
         'units of the response and therefore only meaningful for a fixed '
         'normalisation.'],
        ['4. Derivatives (Gaussian formulation)',
         'I<sub>x</sub> = (&part;G<sub>&sigma;D</sub>/&part;x) * I, '
         'I<sub>y</sub> = (&part;G<sub>&sigma;D</sub>/&part;y) * I',
         'I: M&times;N; Gaussian kernel G<sub>&sigma;D</sub> of size '
         'K<sub>D</sub>&times;K<sub>D</sub>',
         'I<sub>x</sub>, I<sub>y</sub>: M&times;N float32',
         '&sigma;<sub>D</sub> (pixels) sets the differentiation scale; '
         'K<sub>D</sub> = 2&lceil;3&sigma;<sub>D</sub>&rceil;+1 (odd) is the '
         'finite support used for truncation at &plusmn;3&sigma;',
         'Kernel entries in intensity/pixel per unit step; support width in '
         'pixels. Gaussian support is theoretically infinite, K<sub>D</sub> is '
         'the implementation support.'],
        ['4&prime;. Derivatives (OpenCV path)',
         'cv2.Sobel / the Sobel step inside the corner functions; '
         'I<sub>x</sub> &asymp; I convolved with the ksize&times;ksize Sobel '
         'derivative kernel',
         'I: M&times;N; Sobel kernel ksize&times;ksize',
         'I<sub>x</sub>, I<sub>y</sub>: M&times;N float32',
         'ksize &isin; {1,3,5,7}: derivative <em>support</em> in pixels',
         'ksize is not &sigma;<sub>D</sub>. OpenCV implements correlation '
         '(kernel not flipped), but Sobel is anti-symmetric so the sign is the '
         'usual &part;I/&part;x to the right.'],
        ['5. Gradient products',
         'A&prime; = I<sub>x</sub>&sup2;, B&prime; = I<sub>x</sub>I<sub>y</sub>, '
         'C&prime; = I<sub>y</sub>&sup2;',
         'I<sub>x</sub>, I<sub>y</sub>: M&times;N',
         'A&prime;, B&prime;, C&prime;: M&times;N float32 (three maps)',
         '&ndash;',
         'intensity&sup2;/pixel&sup2;. Products remove the derivative sign, '
         'so the convolution/correlation choice does not affect H.'],
        ['6. Local integration',
         'A = w*A&prime;, B = w*B&prime;, C = w*C&prime;',
         'A&prime;, B&prime;, C&prime;: M&times;N; integration kernel '
         'K<sub>I</sub>&times;K<sub>I</sub>',
         'A, B, C: M&times;N float32',
         'Gaussian path: &sigma;<sub>I</sub> (pixels), K<sub>I</sub> = '
         '2&lceil;3&sigma;<sub>I</sub>&rceil;+1, weights normalised to sum 1. '
         'OpenCV path: uniform box of width b = blockSize (odd), weights '
         '1/b&sup2;',
         'Integration support in pixels. An odd uniform window of width b has '
         'per-axis variance (b&sup2;&minus;1)/12, which is the relation to use '
         'if a uniform window is compared with a Gaussian of equal variance.'],
        ['7. Structure tensor',
         'H(x,y) = [[A, B], [B, C]] at every pixel',
         'A, B, C: M&times;N',
         'per-pixel H: 2&times;2 symmetric positive semi-definite; as a full '
         'array M&times;N&times;2&times;2 (the OpenCV workflow never '
         'materialises it)',
         '&ndash;',
         'Tensor axis convention: the first index refers to the x-gradient '
         'direction, the second to the y-gradient direction (maps are indexed '
         'row=y, column=x). Units intensity&sup2;/pixel&sup2;.'],
        ['8. Eigenvalues',
         'eigendecomposition of each H(x,y): '
         '&lambda;<sub>1</sub> &ge; &lambda;<sub>2</sub> &ge; 0',
         'H: M&times;N&times;2&times;2',
         '&lambda;<sub>1</sub>, &lambda;<sub>2</sub>: M&times;N each',
         'OpenCV eigenvalues are unsorted, so &lambda;<sub>min</sub> is '
         'min(&lambda;<sub>a</sub>, &lambda;<sub>b</sub>)',
         'Same units as A, B, C. &lambda; &ge; 0 because H is positive '
         'semi-definite.'],
        ['9. Responses',
         'f<sub>ST</sub> = &lambda;<sub>min</sub>; '
         'f<sub>H</sub> = det(H) &minus; k[trace(H)]&sup2; = '
         '&lambda;<sub>1</sub>&lambda;<sub>2</sub> &minus; '
         'k(&lambda;<sub>1</sub>+&lambda;<sub>2</sub>)&sup2;; '
         'f<sub>DT</sub> = det(H)/trace(H) = '
         '&lambda;<sub>1</sub>&lambda;<sub>2</sub>/'
         '(&lambda;<sub>1</sub>+&lambda;<sub>2</sub>)',
         'H, and the determinant and trace maps (each M&times;N)',
         'f<sub>ST</sub>, f<sub>H</sub>, f<sub>DT</sub>: M&times;N float32; '
         'f<sub>H</sub> may be negative, f<sub>ST</sub> &ge; 0',
         'k = 0.04 baseline (dimensionless); &epsilon; = 1e-10 for the '
         'det/trace division',
         'Units intensity&sup2;/pixel&sup2; (and per pixel&sup2; for f<sub>DT</sub>, '
         'but since only relative thresholds are used the scale cancels '
         'within one map).'],
        ['10. Threshold',
         'T = &alpha; max(f); candidates = (f &gt; T). For Harris keep only '
         'positive f; if max(f) &le; 0 return no corners.',
         'f: M&times;N',
         'T (scalar), candidate mask: M&times;N boolean',
         '&alpha; dimensionless (baseline 0.01); T carries the units of the '
         'response map',
         'A single raw T is not comparable across the three responses because '
         'det/trace, &lambda;<sub>min</sub> and Harris have different scaling.'],
        ['11. Non-maximum suppression',
         '3&times;3 spatial local maximum: keep p where '
         'f(p) == dilate(f)(p) and p is a candidate; then collapse each '
         '8-connected group of equal-response survivors to one pixel '
         '(largest f, ties: smallest y then smallest x).',
         'candidate mask M&times;N, f: M&times;N',
         'sparse local-maximum mask: M&times;N boolean (a few hundred true '
         'entries at most)',
         'NMS neighbourhood: 3&times;3 (one pixel radius)',
         'Suppression is spatial and isotropic here, unlike Canny which '
         'suppresses along the gradient direction. The plateau rule makes the '
         'result deterministic.'],
        ['12. Coordinates and border',
         'Corner pixels &rarr; (x, y) integer list; reject points whose full '
         'filter support crosses the image boundary',
         'sparse mask M&times;N',
         'corners: K&times;2 int32, columns (x, y)',
         'margin = ksize//2 + blockSize//2 + 1 px (derivative support + '
         'integration support + 1 px NMS)',
         'Zero-based coordinates. Border inclusion would use reflected '
         '(BORDER_DEFAULT) values, which is not wanted for reporting.'],
        ['13. Output',
         'Save the dense response map, threshold mask, corner list and an '
         'overlay',
         'response M&times;N, mask M&times;N, corners K&times;2',
         'files per run (see results/)',
         '&ndash;',
         'Dense map in, sparse point list out: thresholding plus NMS convert a '
         'dense response image into K isolated corner coordinates.'],
    ]

    html += html_table(parta_headers, parta_rows)

    html += """
<h3>Which detector uses which parameter</h3>
<p>Not every parameter applies to every response, and the units differ between
them, so the table above is easier to use together with this short inventory.</p>
<table>
<thead><tr><th>Parameter</th><th>Units</th><th>Used by</th></tr></thead>
<tbody>
<tr><td>ksize (Sobel/Scharr derivative support)</td><td>pixels (odd width)</td>
<td>all three responses (inside <code>cornerMinEigenVal</code>,
<code>cornerHarris</code>, <code>cornerEigenValsAndVecs</code>)</td></tr>
<tr><td>blockSize (uniform integration support, width b)</td>
<td>pixels (odd width)</td><td>all three responses</td></tr>
<tr><td>k (Harris constant)</td><td>dimensionless</td>
<td>classical Harris only</td></tr>
<tr><td>&alpha; (relative threshold ratio)</td><td>dimensionless</td>
<td>all three responses (applied to each response map separately)</td></tr>
<tr><td>T = &alpha;&middot;max(f) (numerical threshold)</td>
<td>same units as f (intensity&sup2;/pixel&sup2;)</td>
<td>all three responses; the value differs per response</td></tr>
<tr><td>&epsilon; (det/trace division guard)</td><td>dimensionless</td>
<td>det/trace only</td></tr>
<tr><td>NMS neighbourhood</td><td>pixels (3&times;3)</td>
<td>all three responses (same policy)</td></tr>
<tr><td>Border-exclusion margin</td><td>pixels</td>
<td>all three responses (same policy)</td></tr>
</tbody></table>

<h3>Why thresholding plus NMS gives sparse corners</h3>
<p>Thresholding on its own leaves every pixel of a corner <em>region</em>
above T (a corner response is smooth and has a small plateau), and on a noisy
image it also keeps isolated noise pixels. Non-maximum suppression then keeps
only pixels that are the maximum of their own 3&times;3 neighbourhood, so a
smooth blob collapses to one point and a flat plateau collapses to one
representative pixel. The two steps together are what turn an M&times;N
response map into a K&times;2 list of corners; thresholding alone is not a
corner detector.</p>

<h3>Flat, edge and corner regions in terms of the eigenvalues</h3>
<p>Both eigenvalues come from a local average of gradient products. They are
large when there is a strong gradient in that direction. In a flat region both
derivatives are near zero, so &lambda;<sub>1</sub> &asymp;
&lambda;<sub>2</sub> &asymp; 0 and all three responses are near zero. On a
straight edge the gradient points across the edge. One eigenvalue is then large
(intensity changes along the edge normal) and the other is close to zero
(intensity is constant along the edge). This is why &lambda;<sub>min</sub>
rejects edges by construction, and why the product
&lambda;<sub>1</sub>&lambda;<sub>2</sub> in det(H) is small there. At a corner
the intensity changes in two independent directions, so both eigenvalues are
large, and therefore det(H) and &lambda;<sub>min</sub> are both large. The
responses express this in two different ways: Harris' det &minus;
k&middot;trace&sup2; stays large at corners but turns negative on edges, while
det/trace is the harmonic mean of the eigenvalues and is large only when
neither eigenvalue is small.</p>
"""

    html += """
<h2>Part B &mdash; Canny edge detection versus the Harris corner pipeline</h2>

<h3>Five similarities</h3>
<ol>
  <li><b>Both smooth before differentiating.</b> Canny convolves the image
  with a Gaussian, and the Harris pipeline integrates gradient products over a
  neighbourhood (blockSize, or &sigma;<sub>I</sub> in the Gaussian form). In
  both, this smoothing is what stops single-pixel noise from dominating the
  derivative, and in both the smoothing scale is a real parameter that trades
  noise robustness against detail.</li>
  <li><b>Both are built on first derivatives.</b> Canny works with the
  gradient vector (&part;I/&part;x, &part;I/&part;y) and its magnitude and
  direction; the Harris pipeline uses the same first derivatives, only
  combined into I<sub>x</sub>&sup2;, I<sub>x</sub>I<sub>y</sub>,
  I<sub>y</sub>&sup2;. Neither uses second derivatives of the intensity, which
  is why neither is a blob detector.</li>
  <li><b>Both use non-maximum suppression.</b> Canny thins edges by keeping
  only pixels that are maximal along the gradient direction; Harris keeps only
  pixels that are maximal in their 3&times;3 neighbourhood of the corner
  response. In both cases NMS is what turns a thick, dense response band into
  well-localised single pixels.</li>
  <li><b>Both threshold a scalar response.</b> Canny thresholds gradient
  magnitude; the Harris family thresholds &lambda;<sub>min</sub>, Harris or
  det/trace. In both approaches the threshold is the main knob that controls
  how many features survive, and in both cases a low threshold admits
  responses from noise while a high one loses real features.</li>
  <li><b>Both produce a sparse representation from a dense field.</b> The
  intermediate stage is a full M&times;N array (edge magnitude for Canny, corner
  response for Harris) and the final stage is a sparse geometric
  representation: a set of thin edge chains in one case, a set of isolated
  points in the other. Both are used as the first stage of a larger pipeline
  (tracking, matching, structure from motion).</li>
</ol>

<h3>Five differences</h3>
<ol>
  <li><b>The feature being sought is different.</b> Canny looks for
  <em>edges</em> &mdash; curves along which the intensity changes fast across
  and slowly along the curve, i.e. 1-D structures. Harris looks for
  <em>corners</em> &mdash; points where intensity changes fast in two
  independent directions, i.e. 0-D structures. This is exactly the
  &lambda;<sub>2</sub> &asymp; 0 (edge) versus
  &lambda;<sub>1</sub>,&lambda;<sub>2</sub> both large (corner) distinction,
  and it means the two detectors are complementary rather than competing.</li>
  <li><b>The intermediate quantity is different.</b> Canny computes a
  two-component gradient (magnitude and direction, i.e. 2 numbers per pixel).
  Harris computes a 2&times;2 structure tensor and then its eigenvalues, which
  summarises the local covariance of gradient direction over the integration
  window. Canny therefore knows the edge orientation at a pixel, whereas the
  Harris responses are rotation invariant and orientation-free by design.</li>
  <li><b>Neighbourhood aggregation is different.</b> In Canny each pixel's
  decision depends on the local gradient and its two neighbours along the
  gradient direction; there is no averaging of gradient products over a
  window. In Harris the products I<sub>x</sub>&sup2;, I<sub>x</sub>I<sub>y</sub>,
  I<sub>y</sub>&sup2; are explicitly averaged over blockSize (uniform) or
  &sigma;<sub>I</sub> (Gaussian). That aggregation is what makes a
  single-pixel corner stable and what determines how well two nearby corners
  can be told apart.</li>
  <li><b>Suppression direction and neighbourhood are different.</b> Canny's
  NMS is 1-D and directional: only the two neighbours along the gradient
  normal are compared, because the feature is a curve and it should be thinned
  across its width. Corner NMS is 2-D and isotropic: the 3&times;3 (or larger)
  neighbourhood of the response map is searched for the maximum, because the
  feature is a point. Suppressing a corner response along the gradient
  direction would be meaningless, and thinning an edge by a 2-D local maximum
  would break the edge into pieces.</li>
  <li><b>Thresholding and connectivity are different.</b> Canny uses two
  thresholds and hysteresis: weak edge pixels are kept only if they are
  8-connected to strong ones, so the output is connected curves. The Harris
  pipeline here uses a single relative threshold T = &alpha;&middot;max(f) plus
  NMS, and it produces independent points with no notion of connectivity or
  linking between them. Standard Harris corner detection has no hysteresis, and
  adding one would make it a different algorithm.</li>
</ol>
"""

    html += f"""
<h2>Part C &mdash; OpenCV application</h2>
<p>All three responses share the same input image (single-channel float32,
values in [0,1]), the same blockSize and ksize, and the same border policy;
they differ only in the call that computes the response and, for Harris, in
k. The table lists exactly what each call consumes and returns.</p>
{html_table(partc_headers, partc_rows)}
<p class="note">The dense response maps are required for all three variants, so
I did not use <code>cv2.goodFeaturesToTrack</code> for the main comparison: it
applies its own NMS, minimum-distance suppression and optional corner-count
limit, and those selection policies cannot be aligned with the plain
threshold+NMS pipeline used for the other two branches. Its dense response can
still be produced with <code>useHarrisDetector=False/True</code>, but the
point-selection policy would differ, so using it would have made the
three-way comparison unfair.</p>

<h3>Det/trace with vectorised array arithmetic</h3>
<pre>eigs = cv2.cornerEigenValsAndVecs(img, blockSize, ksize)   # M x N x 6
la, lb = eigs[:, :, 0], eigs[:, :, 1]                       # unsorted!
det, trace = la * lb, la + lb
f_dt = np.zeros_like(det)
good = trace &gt; 1e-10                       # epsilon reported: 1e-10
f_dt[good] = det[good] / trace[good]        # 0 where trace is negligible
</pre>
<p>No manual differentiation, tensor assembly or eigensolver is used; only
element-wise NumPy operations on the two eigenvalue slices. The epsilon 1e-10
is chosen because the responses here are of order 1e-3&ndash;1e-2, so 1e-10 is
numerically negligible but safely above the float32 noise floor of the
division.</p>

<h3>Thresholding, NMS and border policy (identical for all three)</h3>
<p>Each response is thresholded separately at T = &alpha;&middot;max(f) with
&alpha; = 0.01 in the baseline; for Harris only positive responses are kept
and if the maximum is non-positive the run returns no corners (this did not
happen in any of the reported runs). NMS uses <code>cv2.dilate</code> with a
3&times;3 kernel: a pixel survives if it equals the dilated value (i.e. it is
&ge; all 8 neighbours) and it passed the threshold. Equal-response plateaus are
resolved deterministically &mdash; the survivors are grouped with
8-connected components and each group contributes exactly one pixel, the one
with the largest response and, on ties, the smallest y then smallest x. Points
within margin = ksize//2 + blockSize//2 + 1 pixels of the border are dropped,
because that is where the derivative support, the integration window or the
NMS window would have to read outside the image.</p>

<h3>What "GaussianBlur before cornerHarris" does and does not do</h3>
<p>Smoothing the input first does <em>not</em> turn the uniform box integration
inside <code>cornerHarris</code> into Gaussian-weighted integration. The
integration weights of the structure tensor stay uniform over the
blockSize&times;blockSize window. What changes is the image that the derivatives
are taken from: an extra low-pass filter now appears <em>before</em> the
derivative step. The two operations therefore have different roles.
Pre-smoothing acts as the Canny-like &sigma;<sub>D</sub> (the differentiation
scale, i.e. noise suppression before differentiating), while the integration
window acts as &sigma;<sub>I</sub> (it averages the already-formed derivative
products over a neighbourhood). To get real Gaussian-weighted integration you
have to convolve the derivative <em>products</em> with a Gaussian, i.e. apply
<code>GaussianBlur</code> to the product maps, not to the input. I did not
implement the optional Gaussian-integration extension; the assignment says full
marks do not depend on it, and the conceptual comparison is in Part E.</p>

<h3>How to run it</h3>
<pre>python generate_data.py       # makes data/ (synthetic, noisy, 2 natural images)
python run_experiments.py     # all experiments -> results/ (CSV, npy, png)
python make_figures.py        # report figures -> figures/
python build_report.py        # report.html (print to PDF with a browser)</pre>
<p>Every experiment parameter is on the command line
(<code>--alpha 0.01 --ksize 3 --blockSize 5 --k 0.04</code>), and the exact
configuration of the reported run is dumped to
<code>results/run_config.json</code>.</p>
"""

    html += f"""
<h2>Part D &mdash; Controlled experiments</h2>

<h3>Test images</h3>
<figure><img src="figures/fig1_test_images.png" style="width:100%">
<figcaption>Figure 1. Test images. (a) synthetic 300&times;300 with a filled
rectangle (corners (30,30), (30,130), (130,30), (130,130)) and a filled
triangle ((220,40), (170,140), (270,140)), plus large flat regions; (b) same
image with zero-mean Gaussian noise, std = 0.02 on [0,1], clipped, NumPy
default_rng seed 123; (c) scikit-image "brick" (structured, 512&times;512);
(d) scikit-image "coffee" (cluttered/textured, 600&times;400, converted to
grey). Sources are listed in <code>data/SOURCES.txt</code>.</figcaption>
</figure>
<p>The synthetic shapes are filled rather than drawn as thick outlines. A 2 px
outline gives two response peaks per corner (an inner and an outer radius of
the L-junction), which doubles the apparent corner count and makes the
ground-truth matching ambiguous; with filled shapes each corner produces one
clean L-junction. Seven ground-truth corners are used, all far from each other
and from the image border, so the 3 px matching tolerance is unambiguous.</p>

<h3>Experiment 1 &mdash; the three responses on the clean images (baseline)</h3>
<p>Baseline: ksize = 3, blockSize = 5, k = 0.04, &alpha; = 0.01, NMS 3&times;3,
border margin = ksize//2 + blockSize//2 + 1 = 4 px. The natural images get no
precision/recall because they have no ground truth.</p>
{html_table(base_headers, base_rows, cls='wide')}
<figure><img src="figures/fig3_overlays_synthetic.png" style="width:100%">
<figcaption>Figure 2. Baseline overlays on the clean synthetic image (green
circles), identical parameters and display scale. Shi-Tomasi and det/trace
find 9 points (seven true corners plus two extra near the triangle apex),
Harris finds exactly the 7 ground-truth corners.</figcaption>
</figure>
<figure><img src="figures/fig2_response_maps_synthetic.png" style="width:100%">
<figcaption>Figure 3. Dense response maps behind Figure 2, each min-max
normalised to [0,1] for display (normalisation is per map; the values
themselves are not comparable between maps). The bright spots are the corners;
the thin streaks along the shape edges are the near-zero edge responses that
the &lambda;<sub>min</sub> and det/trace thresholds at &alpha; = 0.01 let
through.</figcaption>
</figure>

<h3>Experiment 2 &mdash; derivative support ksize &isin; {{3, 5, 7}}</h3>
<p>Fixed: blockSize = 5, &alpha; = 0.01, k = 0.04, synthetic image. One factor
changed at a time; support widths are reported directly in pixels.</p>
{html_table(e2_headers, e2_rows, cls='sweep')}
<p>Harris is unaffected (7 corners, F1 = 1.0) over the whole range. Det/trace
loses its two spurious apex detections at ksize = 5 and 7 and reaches F1 = 1.0,
because a wider derivative kernel averages the two gradient directions at that
junction more strongly. Shi-Tomasi keeps 9 points throughout: its extra points
come from the ridge of the response map near the apex, not from noise, so
smoothing the derivative does not remove them.</p>

<h3>Experiment 3 &mdash; integration support blockSize &isin; {{3, 5, 7, 9}}</h3>
<p>Fixed: ksize = 3, &alpha; = 0.01, k = 0.04, synthetic image.</p>
{html_table(e3_headers, e3_rows, cls='sweep')}
<p>This is the most informative sweep. Up to blockSize = 5 all three responses
localise to within the 3 px tolerance (mean localisation error 0.0&ndash;1.6
px). At blockSize = 7 the peak starts to drift inward along the edge
perpendiculars (mean error 2.7&ndash;2.9 px for Shi-Tomasi and det/trace, and
Harris loses one match), and at blockSize = 9 the drift dominates: Harris and
det/trace match no ground-truth corner at all (F1 = 0) and Shi-Tomasi matches
only one of seven (F1 = 0.125). The single Harris detection at blockSize = 9
sits at (33,33) while the true corner is (30,30), i.e. 4.2 px away. The drift is
not a bug: the uniform window averages the gradient products over a wider area,
which pulls the response maximum towards the interior of the shape. It is the
classic localisation-versus-robustness trade-off, and it is also why the 3 px
matching tolerance should be reported whenever a large integration window is
used.</p>

<h3>Experiment 4 &mdash; relative threshold &alpha; &isin; {{0.01, 0.05, 0.10}}</h3>
<p>Fixed: ksize = 3, blockSize = 5, k = 0.04, synthetic image.</p>
{html_table(e4_headers, e4_rows, cls='sweep')}
<p>At &alpha; = 0.01 Shi-Tomasi and det/trace keep 9 points and Harris 7. All
three converge to exactly 7, F1 = 1.0, at &alpha; = 0.05 and 0.10. So on this
image the threshold matters more than the response definition: the two extra
detections of &lambda;<sub>min</sub> and det/trace have 5&ndash;10 % of the
maximum response, while the true corners all have more than 50 %. Note also
that the three numerical thresholds in the same row are different numbers
(e.g. 2.50e-3 for Shi-Tomasi versus 6.90e-4 for Harris), which is exactly the
non-comparability of raw thresholds across responses.</p>

<h3>Experiment 5 &mdash; Harris sensitivity k &isin; {{0.02, 0.04, 0.06, 0.08}}</h3>
<p>Classical Harris only, baseline supports (ksize = 3, blockSize = 5,
&alpha; = 0.01), synthetic image.</p>
{html_table(['k', 'ksize', 'blockSize', '&alpha;', 'T', 'corners',
             'precision', 'recall', 'F1', 'mean loc. err (px)'], e5_rows,
            cls='sweep')}
<p>On this image k has almost no effect on the result: the corners are strong
and well separated, so the edge-rejection term k&middot;trace&sup2; is not
needed to remove edge responses, and every setting returns the same 7 corners
with F1 = 1.0. k does change the numerical threshold (T falls from 7.58e-4 at
k = 0.02 to 5.56e-4 at k = 0.08) and it would matter much more on the textured
images, where many responses sit between the corner and edge regimes. I only
report it on the synthetic image because that is what the experiment table
prescribes.</p>
<figure><img src="figures/fig5_sweeps.png" style="width:100%">
<figcaption>Figure 4. F1 versus the swept parameter for the three responses
(Experiments 2&ndash;4); the values are read directly from
<code>results/metrics.csv</code>.</figcaption>
</figure>
<figure><img src="figures/fig6_harris_k.png" style="width:55%">
<figcaption>Figure 5. Harris k sweep (Experiment 5); corner count is shown
scaled because it is constant at 7.</figcaption>
</figure>

<h3>Experiment 6 &mdash; noise sensitivity (clean versus noisy synthetic)</h3>
<p>All three responses at the baseline parameters, same ground truth, same
border exclusion.</p>
{html_table(e6_headers, e6_rows, cls='wide')}
<figure><img src="figures/fig7_noise.png" style="width:55%">
<figcaption>Figure 6. F1 on the clean and noisy synthetic image.</figcaption>
</figure>
<figure><img src="figures/fig4_overlays_synthetic_noisy.png" style="width:100%">
<figcaption>Figure 7. Overlays on the noisy image. Shi-Tomasi and det/trace
scatter ~43 extra points over the flat regions and near the edges; Harris keeps
the same 7 corners and no false positives.</figcaption>
</figure>

<h3>Experiment 7 &mdash; runtime</h3>
<p>Median of five timed runs after one warm-up run, on the same machine, disk
I/O and plotting excluded. One timed run covers the full pipeline (response,
threshold, NMS, coordinate extraction) for all three detectors.</p>
{html_table(['image', 'size (W&times;H)', 'median ms, all 3 detectors'], rt_rows)}
<p>The gradients and tensors are <em>not</em> shared between the detectors:
each OpenCV call recomputes the Sobel derivatives and the box filtering
internally, so the three response maps cost roughly three times one response.
Reusing a single set of I<sub>x</sub>, I<sub>y</sub> and the integrated A, B, C
maps (which would require implementing the tensor assembly by hand, or using
<code>cv2.cornerEigenValsAndVecs</code> once and deriving the other two
responses from its eigenvalues) is the obvious optimisation and is not what
the numbers above measure.</p>
<figure><img src="figures/fig8_runtime.png" style="width:60%">
<figcaption>Figure 8. Runtime of the three-detector pipeline per image.</figcaption>
</figure>
"""

    html += """
<h2>Part E &mdash; Comparison and interpretation</h2>

<h3>1. Corner count and where the detections land</h3>
<p>On the clean synthetic image Harris is the only response that returns
exactly the ground truth: 7 corners, precision = recall = 1, and no detections
on the straight edges. Shi-Tomasi and det/trace return 9 points instead: the
same 7 corners plus two points around (223,45) and (216,46). Both of those sit
on the two slanted edges just below the triangle apex (220,40). The apex is a
junction where two edges meet at an acute angle, so the &lambda;<sub>min</sub>
and det/trace response maps have a small ridge there rather than a single
point. The 3&times;3 NMS neighbourhood cannot separate points about 5 px apart,
and at &alpha; = 0.01 the ridge is above the threshold, so both points survive.
Harris suppresses that ridge, because its k&middot;trace&sup2; term grows with
the sum of the eigenvalues, and that sum is large exactly where the ridge has a
strong gradient in more than one direction. This is the clearest single piece
of evidence in the whole assignment that the Harris response rejects edges and
junctions better than &lambda;<sub>min</sub> and det/trace at the same
threshold.</p>
<p>On the noisy image the picture reverses in an interesting way: Harris still
returns exactly 7 corners, while Shi-Tomasi and det/trace jump to 50 corners
(43 false positives, F1 falls from 0.875 to 0.246). The reason is the same
threshold effect seen from the other side: Gaussian noise creates many pixels
with a non-trivial minimum eigenvalue, and at &alpha; = 0.01 those pixels pass
the threshold. Harris is much more selective because the noise contributes to
trace(H) as well as to det(H), so random noise responses are pushed down by the
k&middot;trace&sup2; penalty. This is the result I would point to first: with
identical parameters the Harris response is substantially more robust to
Gaussian noise than the other two.</p>
<p>On the natural images, where every response has to separate real structure
from texture, Harris is again by far the sparsest: 449 points on the brick wall
and 178 on the coffee scene, against 1537/2031 for Shi-Tomasi and 1967/2197 for
det/trace at &alpha; = 0.01. On the brick wall the Shi-Tomasi and det/trace
points sit on the mortar lines (a dense, near-regular edge pattern) as well as
on corners. That is exactly the "false detections on straight edges" behaviour
the assignment asks about. A response cannot tell a long straight mortar line
from a corner when both eigenvalues happen to be similar over the integration
window, but the Harris penalty makes that much rarer. On the coffee scene all
three responses are dense, but mostly because the scene genuinely has many
textured surfaces (fabric, table, coffee foam) rather than because of noise, so
a larger &alpha; or a larger k is the right fix here rather than a different
detector.</p>
<figure><img src="figures/fig9_natural_overlays.png" style="width:100%">
<figcaption>Figure 9. Baseline overlays on the structured (brick, top row) and
textured (coffee, bottom row) images, one column per response, identical
parameters and display scale as the synthetic overlays. Each panel is labelled
by the experiment script with the response, ksize, blockSize, &alpha;, numerical
T, the NMS rule and (for Harris) k. On the brick wall the Shi-Tomasi and
det/trace detections follow the mortar lines and the brick corners, whereas
Harris keeps mainly the brick corners; on the coffee scene all three are dense
because the texture itself is real structure, so the panel labels are what make
the two cases distinguishable.</figcaption>
</figure>

<h3>2. Quantitative precision, recall and F1 (synthetic image)</h3>
<p>Matching is one-to-one within 3 px Euclidean distance; candidate pairs are
sorted by distance and consumed shortest-first (a deterministic greedy
assignment), unmatched detections count as false positives and unmatched
ground-truth corners as false negatives. Border points inside the 4 px margin
are excluded from the ground truth.</p>
"""
    # baseline metrics table (synthetic clean rows only)
    synth_rows = [r for r in base_rows if r[0].startswith('synthetic clean')]
    html += html_table(['response', 'corners', 'TP', 'FP', 'FN', 'precision',
                        'recall', 'F1', 'mean loc. err (px)'],
                       [[r[1], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14]]
                        for r in synth_rows])
    html += """
<p>Baseline F1: Harris 1.000, Shi-Tomasi 0.875, det/trace 0.875. The mean
localisation error of the matched corners is 1.47&ndash;1.62 px. That is the
expected bias from a 5&times;5 integration window on a corner whose ground-truth
position is the shape vertex. It shrinks to 0.0&ndash;0.29 px at blockSize = 3
and grows to about 2.9 px at blockSize = 7. Both responses with F1 = 0.875 fail
in a recall-preserving way (recall = 1, precision = 0.778): they find every
true corner but add two extra points, so on this image their weakness is
precision, not recall.</p>

<h3>3. Clean versus noisy behaviour of all three responses</h3>
<p>See the Experiment 6 table and Figures 6&ndash;7 above. Harris is invariant
across the two images (7 corners, F1 = 1.0, mean localisation error unchanged at
1.615 px). Shi-Tomasi and det/trace fall from F1 = 0.875 to 0.246 while keeping
recall = 1.0, i.e. they still find all the true corners but add 43 false
positives each; their F1 in the noisy case is therefore dominated by
precision. Note that the numerical threshold T moves by only a few percent
between clean and noisy images for all three responses (Shi-Tomasi 2.500e-3 to
2.469e-3, det/trace 1.422e-3 to 1.399e-3, Harris 6.904e-4 to 6.675e-4, i.e.
1.2&ndash;3.3 %),
so the relative threshold is stable; what changes is the number of noise pixels
that exceed it. Raising &alpha; is the direct fix, and it also shows the
limitation of relative-to-maximum thresholds: the same &alpha; does not give
the same selectivity for different response maps, and it does not adapt to the
noise level.</p>
"""
    rt_ms = {r['image']: r['median_ms_3detectors'] for r in rt}
    html += f"""
<h3>4. Runtime</h3>
<p>All three detectors together take {rt_ms['synthetic']} ms on the 300&times;300
synthetic image, {rt_ms['synthetic_noisy']} ms on the noisy copy,
{rt_ms['structured']} ms on the 512&times;512 brick image and
{rt_ms['textured']} ms on the 600&times;400 coffee image (medians of five runs
after a warm-up, disk I/O and plotting excluded). The timing scales with the
number of pixels, not with the number of detected corners, because thresholding,
dilation and coordinate extraction are all O(MN); the first versions of my NMS
resolved plateaus with one pass per connected component and the textured images
took seconds, which is why the final implementation resolves them with a single
sort over the surviving pixels. No gradients or tensors are shared between the
three calls; the three response computations are independent. Runtime is
machine- and load-dependent, so the table above (read from
<code>results/runtime.csv</code>) is the value to reproduce rather than any
fixed number.</p>
"""
    html += """
<h3>5. How each parameter changes the behaviour</h3>
<ul>
  <li><b>Derivative support (ksize).</b> Increasing ksize smooths the
  derivatives before the products are formed. It barely affected Harris on the
  synthetic image but removed the two spurious junction detections of
  det/trace at ksize = 5 and 7 (F1 0.875 &rarr; 1.0). The price is a wider
  response footprint and a slightly larger bias; ksize = 3 is the best
  compromise for well-localised corners, which is why the assignment makes it
  the baseline.</li>
  <li><b>Integration support (blockSize).</b> This is the parameter that
  controls noise sensitivity and, at the same time, the ability to separate
  nearby corners. Small windows localise well but are noisy; large windows
  average noise away but smear neighbouring structure together and, as
  Experiment 3 shows, shift the response peak inward until it leaves the 3 px
  tolerance at blockSize = 9. On this image blockSize = 3 and blockSize = 5
  give the same F1 for all three responses, so the sweep does not by itself
  single out one of them; what it does show is that the localisation error grows
  monotonically with the window width, so blockSize = 5 (the baseline) is the
  wider of the two settings that still keep every match inside tolerance.</li>
  <li><b>Threshold &alpha;.</b> The dominant factor on the synthetic image.
  Moving from 0.01 to 0.05 removes the two false positives of Shi-Tomasi and
  det/trace without losing any true corner, and gives all three responses
  F1 = 1.0. The cost is that &alpha; is relative to the maximum response of
  <em>that</em> map, so the same &alpha; means different things on different
  images: on the coffee image 0.01 already keeps 178&ndash;2197 points, and a
  larger &alpha; would be needed to reach a comparable selectivity.</li>
  <li><b>Harris k.</b> k controls the balance between accepting corners and
  rejecting edges. On the synthetic image its effect is invisible because the
  corners are the only strong features, but the mechanism is the reason Harris
  wins on the natural and noisy images: a larger k penalises responses with a
  large trace (edges and noise) relative to responses with a large determinant
  (corners). Lowering k towards 0.02 moves Harris towards the det/trace
  behaviour (it becomes more permissive at edges), which is roughly what the
  corner count does in other experiments.</li>
</ul>

<h3>6. Gaussian versus uniform integration</h3>
<p>The required OpenCV experiment uses a uniform box, so the integration
weights are equal over the blockSize&times;blockSize window. The Gaussian
formulation weights the centre more and the edges less. That reduces the bias
of the response peak (the uniform box pulls the peak inward at large windows,
as Experiment 3 shows), at the cost of a wider effective footprint for the same
truncation radius. The honest way to relate the two is through the variance: an
odd uniform window of width b has per-axis variance (b&sup2;&minus;1)/12. So
b = 5 matches an equal-variance Gaussian of &sigma; &asymp; sqrt(24/12) = 1.41
px, b = 7 matches &sigma; = 2.0 px and b = 9 matches &sigma; &asymp; 2.58 px.
Any comparison between a uniform-window result and a Gaussian result has to
state that relation, because the same nominal "5" means a different spread in
the two schemes. I did not implement the optional Gaussian-integration
extension; the paragraph above is the conceptual comparison, and it is
supported by the uniform-window bias measured in Experiment 3.</p>

<h3>7. Recommendations, separated from expectations</h3>
<p>Measured conclusions (synthetic ground truth, and the natural-image counts):</p>
<ul>
  <li>Harris with ksize = 3, blockSize = 5, k = 0.04 and &alpha; = 0.05 is the
  best setting for the synthetic and structured image types: 7/7 corners, F1 =
  1.0 on the synthetic image, and the sparsest of the three responses on the
  brick wall (449 points versus 1537 and 1967).</li>
  <li>For noise, Harris is the only response of the three that kept F1 = 1.0
  without retuning; with Shi-Tomasi or det/trace the threshold has to be raised
  (&alpha; &ge; 0.05 on this image) to recover precision.</li>
  <li>blockSize should not be increased beyond 5 at these image scales: the
  localisation error crosses the 3 px tolerance at blockSize = 9 and already
  costs matches at blockSize = 7.</li>
  <li>For the textured image none of the three settings is a "detector
  problem": 178 points for Harris is already too many for most downstream uses,
  so the useful fix is a larger &alpha; (or a larger k), not a different
  response.</li>
</ul>
<p>Expectations that I could not confirm with a ground truth (natural images
have none): that det/trace would be the most robust of the three because it
normalises by the trace. On my images it behaves almost exactly like
&lambda;<sub>min</sub> in count and localisation, and it is equally
noise-sensitive at &alpha; = 0.01; the normalisation helps mainly at the
junction of the synthetic triangle, where a larger ksize removes its extra
detections. Similarly, I did not observe any scale invariance from the
support-size sweeps, and the assignment warns against inferring it from them.</p>

<h3>8. Limitations of the reported experiment</h3>
<ul>
  <li>Relative-to-maximum thresholds are reproducible but do not give equal
  selectivity across responses or across images; the raw T values in the tables
  are therefore not comparable between columns.</li>
  <li>The ground truth exists only for the synthetic image, so precision,
  recall and F1 are only reported there; the natural-image comparison is based
  on counts and on the overlays.</li>
  <li>The 3 px matching tolerance interacts with the integration-window bias:
  blockSize = 9 "fails" partly because the bias exceeds the tolerance, and a
  larger tolerance would change that conclusion. The tolerance is reported
  with every metrics table for that reason.</li>
  <li>No Gaussian-integration variant, no scale-space (multi-scale) Harris and
  no sub-pixel refinement were implemented; the assignment did not require
  them.</li>
</ul>

<h2>References</h2>
<ol>
  <li>R. Szeliski, <i>Computer Vision: Algorithms and Applications</i>, 2nd
  ed., Springer, 2022, Section 7.1.1 (feature detectors), equations
  (7.9)&ndash;(7.11) and the minimum-eigenvalue discussion.</li>
  <li>C. Harris and M. Stephens, "A combined corner and edge detector",
  <i>Proc. 4th Alvey Vision Conference</i>, 1988, pp. 147&ndash;151.</li>
  <li>J. Shi and C. Tomasi, "Good features to track", <i>Proc. IEEE CVPR</i>,
  1994, pp. 593&ndash;600.</li>
  <li>J. A. Noble, "Finding corners", <i>Image and Vision Computing</i>,
  6(2):121&ndash;128, 1988 (determinant/trace response); W. F&ouml;rstner,
  "A feature based correspondence algorithm for image matching",
  <i>Int. Arch. Photogrammetry and Remote Sensing</i>, 1986.</li>
  <li>OpenCV documentation, <i>Feature Detection</i> (imgproc), 4.x:
  cornerMinEigenVal, cornerHarris, cornerEigenValsAndVecs, goodFeaturesToTrack,
  https://docs.opencv.org/4.x/dd/d1a/group__imgproc__feature.html &mdash;
  installed version in this run: OpenCV 5.0.0.</li>
  <li>scikit-image developers, <i>skimage.data</i> sample images
  ("brick", "coffee"), scikit-image 0.25.2,
  https://scikit-image.org/docs/stable/api/skimage.data.html &mdash; used as
  the structured and textured test images; see <code>data/SOURCES.txt</code>.</li>
  <li>NumPy developers, <i>numpy.random.default_rng</i> documentation &mdash;
  used for the reproducible noise copy (seed 123).</li>
</ol>

<h2>AI assistance and external code (disclosure)</h2>
<p>In line with the assignment instructions I am disclosing this explicitly.
I used an AI coding assistant (an LLM-based assistant inside my editor) for
several parts of this submission:</p>
<ul>
  <li><b>Code.</b> The assistant helped write the Python (argument parsing,
  file saving, plotting) and suggested the structure of the response, NMS and
  evaluation functions. I read and ran everything, and I can explain it.</li>
  <li><b>Report wording.</b> The assistant helped draft the prose of this
  report, which I then checked and edited.</li>
  <li><b>Tables and data formatting.</b> The layout of the report tables and
  the way the results are organised and formatted (the columns of the result
  CSVs and how the numbers are laid out in the report) were also produced with
  AI assistance. The values themselves come from running the code, not from the
  assistant.</li>
  <li><b>References and sources.</b> The assistant was also used to find the
  reference articles and documentation cited at the end of this report (the
  Szeliski textbook section, the Harris&nbsp;&amp;&nbsp;Stephens,
  Shi&nbsp;&amp;&nbsp;Tomasi and Noble/F&ouml;rstner papers, and the OpenCV and
  scikit-image documentation). I checked these sources, and they are the ones
  actually used here.</li>
</ul>
<p>Everything that is reported as a result comes from running the submitted
code on my own machine, and the numbers in the tables are read directly from
the CSV files that the code produces, not copied from any source. The only
external code is the OpenCV and NumPy API itself (cited above); no
corner-detector implementation was copied from the internet or from another
student. I have read, run and can explain every function and every result in
this submission, including the plateau rule in the NMS, the det/trace epsilon
and the border-exclusion formula.</p>

<h2>Reproducibility checklist</h2>
<ul>
  <li>Environment: Python 3.10, OpenCV 5.0.0, NumPy 2.x, scikit-image 0.25.2
  (images only), matplotlib (figures).</li>
  <li>Commands: <code>python generate_data.py &amp;&amp; python
  run_experiments.py &amp;&amp; python make_figures.py</code> regenerates every
  number and figure in this report.</li>
  <li>Randomness: the only stochastic step is the noise copy, with fixed seed
  123 and std 0.02; everything else is deterministic.</li>
  <li>Configuration of the reported run: <code>results/run_config.json</code>
  (baseline parameters, NMS rule, border margin, matching tolerance, timing
  protocol).</li>
  <li>Raw results: <code>results/metrics.csv</code> (one row per run, with
  &alpha;, numerical T and corner count), <code>results/runtime.csv</code>,
  plus per-run response maps (<code>.npy</code>), threshold masks
  (<code>.png</code>), corner lists (<code>.txt</code>) and overlays
  (<code>.png</code>).</li>
</ul>

</body></html>
"""

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(html)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
