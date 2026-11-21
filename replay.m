% Regenerate the 360 plotted TPR and FPR values of Figure 7 (Sensors 2018, 18(3), 904) in MATLAB or GNU Octave.
% rng('default') is the Mersenne Twister seeded with 5489; Octave loads the same state from the text file.
% Compares with the marker positions read from the article PDF (extract_figure_points.py).
% Tolerance: 0.00015 in axis units (a PDF marker position has no printed digits).

methods = {'VWRD', 'PCA+SVM', 'DCNN+SVM', 'CNN', 'Proposed Method', 'Method in [13]', 'Method in [15]', 'Method in [16]'};
first = [9916 9956 9996 10036 10076 10116 10156 10196];       % first draw (0-based) of each method's TPR block
ab = [0.7560 0.9560 0.0366 0.1366;     % TPR lo, TPR hi, FPR lo, FPR hi
      0.7526 0.9525 0.0444 0.1444;
      0.8434 0.9435 0.0045 0.1645;
      0.6245 0.7846 0.1148 0.2149;
      0.8228 0.9829 0.0309 0.1309;
      0.5814 0.9813 0.0535 0.2536;
      0.2944 0.8943 0.0113 0.0912;
      0.5745 0.7345 0.0260 0.1260];
tol = 0.00015;

if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
stream = rand(10236, 1);

lines = strsplit(strtrim(fileread('Sensors-2018-PMC5876601-10.3390--s18030904-urban-area-detection-scatter.csv')), "\n");
hdr = strsplit(strtrim(lines{1}), ',');
col = @(name) find(strcmp(hdr, name));
ok = 0; n = 0;
for i = 2:numel(lines)
  f = strsplit(strtrim(lines{i}), ',');
  if ~strcmp(f{col('figure')}, 'Figure 7'), continue; end
  k = find(strcmp(methods, f{col('method')}));
  d = str2double(f{col('dot')});
  tpr = ab(k,1) + (ab(k,2) - ab(k,1)) * stream(first(k) + d);         % stream(i) is 0-based draw i-1
  fpr = ab(k,3) + (ab(k,4) - ab(k,3)) * stream(first(k) + 20 + d);
  ok = ok + (abs(str2double(f{col('TPR')}) - tpr) <= tol) + (abs(str2double(f{col('FPR')}) - fpr) <= tol);
  n = n + 2;
end
fprintf('\n%d of %d TPR and FPR values of the %d markers of Figure 7 within %g of rng(''default'') rand() draws in MATLAB/Octave.\n', ok, n, n / 2, tol);
