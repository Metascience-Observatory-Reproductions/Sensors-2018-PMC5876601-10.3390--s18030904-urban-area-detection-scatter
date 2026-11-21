# Reproducing data in "Urban Area Detection in Very High Resolution Remote Sensing Images Using Deep Convolutional Neural Networks" with a random number generator

**Summary**

- The positions of all 180 markers of Figure 7 (DigitalGlobe dataset; TPR on x, FPR on y; 360 values) equal `lo + (hi - lo) * rand` of MATLAB's default stream (Mersenne Twister, seed 5489). `python replay.py` reproduces all 360 within 0.00015.
- The 8 methods use 16 consecutive blocks of 20 draws, TPR then FPR per method (draws 9916-10235). The Proposed Method's markers appear in both panels and use the same draws.
- The paper presents the markers as results: "each scatter point indicates a pair of TPR and FPR" (Figure 7 caption). It never says they were simulated.
- Each block's width `hi - lo` is within 0.00007 of 0.2, 0.1, 0.16, 0.4, 0.6 or 0.08; for 7 of 16 blocks the range centre equals the Table 6 average within 0.0003. No other window of the first 300,000 draws fits any block.
- Not reproduced: the 900 markers of Figure 5 (Google Earth dataset).

## Paper

Tian T, Li C, Xu J, Ma J. "Urban Area Detection in Very High Resolution Remote Sensing Images Using Deep Convolutional Neural Networks". *Sensors* 2018; 18(3): 904.
DOI: [10.3390/s18030904](https://doi.org/10.3390/s18030904) · Europe PMC: [PMC5876601](https://europepmc.org/article/PMC/PMC5876601)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 7 (page 12) has two scatter plots of FPR against TPR, 20 markers for each of 8 urban-area detection methods (left: VWRD, PCA+SVM, DCNN+SVM, CNN, Proposed Method; right: Methods in [13], [15], [16], Proposed Method). The values are marker positions in the article's vector graphics (`extract_figure_points.py`).

- Figure 7 caption: "The results of different methods for urban area detection on the DigitalGlobe dataset, where each scatter point indicates a pair of TPR and FPR."
- Section 3.3: "Figure 7 shows the results of different methods for urban area detection involving all the images, where each scatter point indicates a pair of TPR and FPR."
- Section 3.1: "we use 40 images"; "half of the images are randomly chosen as training samples, and the rest are used for testing"; "we repeat the procedure 10-times, which are then averaged"; "we use all images to evaluate" the unsupervised methods.
- That split and the random choice of K-means patches are the only randomness described. There is no data availability statement. The plotting software is not named; the markers look like MATLAB's defaults (not verified).

## Finding

```matlab
rng('default')                       % MATLAB's startup state: Mersenne Twister, seed 5489
rand(9916, 1);                       % 9916 earlier draws
% columns: 1 VWRD, 2 PCA+SVM, 3 DCNN+SVM, 4 CNN, 5 Proposed Method, 6 Method in [13], 7 Method in [15], 8 Method in [16]
%          TPR lo  TPR hi  FPR lo  FPR hi
range = [0.7560  0.9560  0.0366  0.1366;
         0.7526  0.9525  0.0444  0.1444;
         0.8434  0.9435  0.0045  0.1645;
         0.6245  0.7846  0.1148  0.2149;
         0.8228  0.9829  0.0309  0.1309;
         0.5814  0.9813  0.0535  0.2536;
         0.2944  0.8943  0.0113  0.0912;
         0.5745  0.7345  0.0260  0.1260];
TPR = zeros(20, 8);
FPR = zeros(20, 8);
for k = 1:8
    TPR(:, k) = range(k,1) + (range(k,2) - range(k,1)) * rand(20, 1);   % 20 draws
    FPR(:, k) = range(k,3) + (range(k,4) - range(k,3)) * rand(20, 1);   % the next 20 draws
end
% Figure 7, left panel: columns 1-5; right panel: columns 5-8 (column 5 is plotted in both panels)
```

- Dot *k* of a method is its *k*-th value, in the PDF's drawing order. Draws are uniform on (0, 1) and the values are **unrounded**.
- Stream positions are 0-based: method *m* (1-8) uses draws 9916 + 40(*m* - 1) onward, 20 for TPR, then 20 for FPR. The blocks follow each other with no gap.
- `lo` and `hi` are determined only to about 0.0001: they are the 4-decimal pair with the smallest largest residual. The widths `hi - lo` come out at 0.2, 0.2, 0.1, 0.16, 0.16, 0.4, 0.6, 0.16 (TPR) and 0.1, 0.1, 0.16, 0.1, 0.1, 0.2, 0.08, 0.1 (FPR). TPR and FPR are separate blocks; nothing is derived.
- The paper does not say the values were simulated.

**Tolerance.** A marker position in a PDF has no printed digits, so `replay.py` accepts 0.00015 in axis units (0.035-0.06 pt; 4-decimal rounding alone gives 0.00005). The largest difference is 0.00013. The screen's kit used a float32-sized tolerance and so reports "0 of 19"; that is a tolerance artefact.

`python replay.py` (NumPy only) and `octave --no-gui --quiet replay.m` (MATLAB or Octave; Octave loads `mt19937_seed5489_state.txt` because its `rng('default')` is another stream) both end with:

```
360 of 360 TPR and FPR values of the 180 markers of Figure 7 within 0.00015 of rng('default') rand() draws
```

## Published vs generated values

First dot of each method and panel; `compare.csv` has all 180. Both columns are read or generated at 5 decimals; "draw" is the 0-based stream position.

<table>
<tr><th rowspan="2">panel</th><th rowspan="2">method</th><th colspan="4">TPR (x axis)</th><th colspan="4">FPR (y axis)</th></tr>
<tr><th>draw</th><th>published</th><th>generated</th><th>diff</th><th>draw</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>left</td><td>VWRD</td><td>9916</td><td>0.81966</td><td>0.81962</td><td>4.49e-05</td><td>9936</td><td>0.07663</td><td>0.07667</td><td>-3.61e-05</td></tr>
<tr><td>right</td><td>Method in [13]</td><td>10116</td><td>0.62605</td><td>0.62600</td><td>4.79e-05</td><td>10136</td><td>0.08818</td><td>0.08813</td><td>4.88e-05</td></tr>
<tr><td>left</td><td>PCA+SVM</td><td>9956</td><td>0.89786</td><td>0.89783</td><td>3.44e-05</td><td>9976</td><td>0.04706</td><td>0.04703</td><td>3.11e-05</td></tr>
<tr><td>right</td><td>Method in [15]</td><td>10156</td><td>0.46781</td><td>0.46791</td><td>-9.60e-05</td><td>10176</td><td>0.02921</td><td>0.02924</td><td>-2.95e-05</td></tr>
<tr><td>left</td><td>DCNN+SVM</td><td>9996</td><td>0.91653</td><td>0.91655</td><td>-1.88e-05</td><td>10016</td><td>0.07668</td><td>0.07664</td><td>4.19e-05</td></tr>
<tr><td>right</td><td>Method in [16]</td><td>10196</td><td>0.67701</td><td>0.67704</td><td>-2.92e-05</td><td>10216</td><td>0.10554</td><td>0.10549</td><td>4.78e-05</td></tr>
<tr><td>left</td><td>CNN</td><td>10036</td><td>0.74838</td><td>0.74841</td><td>-3.02e-05</td><td>10056</td><td>0.12556</td><td>0.12550</td><td>5.52e-05</td></tr>
<tr><td>left</td><td>Proposed Method</td><td>10076</td><td>0.97994</td><td>0.97995</td><td>-9.07e-06</td><td>10096</td><td>0.12182</td><td>0.12176</td><td>5.63e-05</td></tr>
<tr><td>right</td><td>Proposed Method</td><td>10076</td><td>0.97994</td><td>0.97995</td><td>-9.07e-06</td><td>10096</td><td>0.12181</td><td>0.12176</td><td>4.63e-05</td></tr>
</table>

## Figure overlays

Red ring: a published marker the generator reproduces. Black `+`: the generated value. Grey ring: a marker that is not reproduced (none in Figure 7; `python make_overlays.py`).

![Figure 7: 180 of 180 markers reproduced](overlays/figure_7_overlay.png)
Figure 7 of Tian et al. 2018 (CC BY 4.0), with markers added.

## Blocks by seed

One generator and one seed; the 16 blocks are the 8 methods' TPR and FPR draws.

<table>
<tr><th>seed</th><th>generator</th><th>blocks</th><th>cells</th><th>draws used (0-based)</th><th>where</th></tr>
<tr><td>5489</td><td>MATLAB <code>rand</code> = NumPy <code>RandomState(5489).random_sample</code> (<code>numpy_legacy:uniform</code>)</td><td>16</td><td>360</td><td>9916-10235</td><td>Figure 7: left panel 200 cells (5 methods), right panel 160 cells (4 methods)</td></tr>
<tr><td><b>total</b></td><td></td><td><b>16</b></td><td><b>360</b></td><td><b>9916-10235 (320 draws)</b></td><td></td></tr>
</table>

The blocks are contiguous and each draw is used once: the Proposed Method's right-panel markers re-plot its left-panel values (40 more cells, no new draws). Draws 0-9915 are used by no block of Figure 7.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 1,080 markers are read from Figures 5 and 7 (900 and 180). Largest tick residual of the axis calibration: 0.00016 and 0.00009 axis units.
2. **Round widths.** A free fit of each block to `lo + width * u` gives a width within 0.00007 of a multiple of 0.01 in all 16 blocks; largest residuals 3.6e-05 to 1.1e-04.
3. **Controls.** For each block, every 20-draw window of seed 5489 at positions 0-299,979 was fitted with a free `lo + (hi - lo) * u`. Only the block's own position fits within 0.00015; the next-best correlation is 0.83-0.93 (own: 1.000).
4. **Same markers in both panels.** The Proposed Method's 20 markers differ between panels by at most 0.00011 (TPR) and 0.00010 (FPR).
5. **Centres against Table 6.** The centre `(lo + hi) / 2` equals the Table 6 average (DigitalGlobe) within 0.0003 for 7 of 16 values: VWRD TPR, PCA+SVM TPR, DCNN+SVM FPR, CNN TPR and FPR, Method in [16] TPR and FPR (e.g. VWRD TPR 0.8560, CNN TPR 0.7046). The other 9 differ by 0.0010-0.1043 (Proposed Method TPR 0.9029 against 0.9100). An unrelated value would land that close about 0.2% of the time.
6. **Table 6 against the markers.** The mean of the 20 markers differs from the Table 6 average by 0.0012-0.0738 for all 16 values. The "±" values of the supervised methods (0.0015-0.0061) are far below the SD of their markers (0.0271-0.0560).
7. **Marker counts.** Every method has 20 markers in Figure 7, although Section 3.1 says the unsupervised methods were evaluated on "all images" (40). Figure 5 has 100 markers per method (200 images).
8. **Tables 2 and 4.** Table 4 (DigitalGlobe, n = 15) is identical to Table 2 (Google Earth, n = 21) in all 72 cells; Table 5 matches Table 2 in none.

`screen/` holds an independent `rngdetect screen` (CPU, default matchers) of the 18 columns of Figure 7 and of Figure 5 (`screen/make_inputs.py`). On Figure 7 it reports three partial runs of seed 5489 at the positions above (10, 7 and 6 values; the positions carry about 0.0001 of noise). On Figure 5 it timed out after 600 s with no hit, so it neither confirms nor excludes a match.

## Not explained

- **Figure 5 (page 10, 900 markers).** Not reproduced by this stream (best |r| 0.466 over every 100-draw window, `checks.py` item 4) nor found by the screen (inconclusive). They may be measured values, or come from a generator or seed that was not searched.
- **Draws 0-9915.** What used them, if anything, is unknown.
- **The constants.** `lo` and `hi` are not round; only the widths and, for 7 values, the centres are. Why 9 centres differ from Table 6 is unknown.
- **What a marker is.** The paper does not say whether a marker is a test image, a repetition or something else, nor why methods evaluated on 40 images have 20 markers.
- **How the values reached the figure.** A match does not say.

## Technical notes

- MATLAB's `rand` builds each double from two 32-bit Mersenne Twister outputs, as NumPy's `RandomState.random_sample` does. The detector labelled the stream `numpy_legacy:uniform`, seed 5489, and reported only the Proposed Method's left-panel TPR block (kit block F1B1). The other 15 blocks were found here by scanning each group of markers against the same stream.
- `replay.py` fits nothing: the constants are in `RECIPE`. A marker is located at the centre of its bounding box (the plus: where its strokes cross); another convention shifts a block by a constant that `lo` and `hi` absorb.

## Open checks

- The authors' code or the per-image results behind Figure 7 and Table 6 would show what a marker is and where the values came from.
- No earlier version of the work (thesis, preprint) was looked for.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC5876601.1/PMC5876601.1.pdf [page 12], x 'p12-fam0' | `np.random.seed(5489)`, then `207.7074266428781 + 66.21985803231266 * np.random.random_sample(10096)` | `rng('default')`, then `207.7074266428781 + 66.21985803231266 * rand(10096, 1)` | 10076–10095 | 0 of 19 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Sensors-2018-PMC5876601-10.3390--s18030904-urban-area-detection-scatter.csv` | the 1,080 markers read from Figures 5 and 7 (PDF x, y in pt; TPR, FPR on the axes) |
| `axes.csv`, `tables.csv` | tick marks used for the axis calibration; Tables 1-6 transcribed from the article XML |
| `extract_figure_points.py`, `extract_tables.py` | read the markers from the article PDF and the tables from its XML (both kept in `sources/`) |
| `replay.py`, `replay.m` | regenerate the 360 values (NumPy; MATLAB/Octave with `mt19937_seed5489_state.txt`); `replay.py` writes `compare.csv` |
| `compare.csv` | published, generated (exact) and difference for each dot, with stream positions |
| `checks.py` | the supporting observations |
| `make_overlays.py`, `overlays/` | the Figure 7 overlay |
| `screen/` | input and output of the independent `rngdetect screen` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
python extract_figure_points.py   # optional: rebuilds the CSV from sources/10.3390--s18030904.pdf
python make_overlays.py           # optional: redraws overlays/ (needs the same PDF)
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Acknowledgments). "This work was supported by the National Natural Science Foundation of China under Grants 41701417, 61773295 and 61503288, the Fundamental Research Funds for the Central Universities, China University of Geosciences (Wuhan) and the Provincial Natural Science Foundation of Hubei under Grant 2016CFB278."
