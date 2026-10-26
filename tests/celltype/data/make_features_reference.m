function make_ref(outfile)
% Reference for the cell-type feature port (synthetic inputs, MATLAB pipeline of
% buildNormalizedFeatures / computeGlobalNormalization / classifyExternalUnits).
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'priv'));
rng(7);
n = 40; ne = 10; N = n + ne;
srs = [20000 30000 10000 20000 20000];
sr = srs(randi(numel(srs), 1, N));
L = round(sr * 4.1e-3); t0 = round(sr * 1.3e-3);
wf = nan(max(L), N);
for u = 1:N
    t = (1:L(u))';
    w = (0.12 + 0.1 * rand) * 1e-3 * sr(u);
    d = (0.5 + 0.6 * rand) * 1e-3 * sr(u);
    wf(1:L(u), u) = (-exp(-((t - t0(u)) / w).^2) + (0.15 + 0.3 * rand) * exp(-((t - t0(u) - d) / (2 * w)).^2)) ...
        * (20 + 200 * rand) + 0.5 * randn(L(u), 1);
end
% short waveform (edge padding), too short, all zero
wf(:, 3) = nan; wf(1:25, 3) = wf_short();  sr(3) = 20000;
wf(:, 4) = nan; wf(1:3, 4) = [0.2; -3; 0.5]; sr(4) = 10000;
wf(:, 5) = nan; wf(1:40, 5) = 0;
trains = cell(1, N);
for u = 1:N
    r = 0.5 + 8 * rand; ns = round(r * 120);
    isi = exp(0.8 * randn(ns, 1)); b = rand(ns, 1) < 0.25; isi(b) = isi(b) * 0.05;
    st = cumsum(isi); st = st / st(end) * 120;
    trains{u} = st;
end
trains{6} = trains{6}(1:30);
groups = repelem(["A";"B";"C"], [20; 12; 8]);
is_ref = rand(n, 1) < 0.7; is_ref(1:20) = true;
groups_e = repelem(["A";"B"], [6; 4]);

cfgs = {};
cfgs{1} = struct('name', 'default', 'ph', [], 'pu', [], 'grp', true, 'ref', false);
cfgs{2} = struct('name', 'reference', 'ph', [], 'pu', [], 'grp', true, 'ref', true);
cfgs{3} = struct('name', 'nogroup', 'ph', struct('ACGNormalization', "baseline", 'WaveformEdgeMode', "zero", ...
    'WaveformTargetSamplingRate', 60000, 'WaveformPreTrough', 0.5, 'WaveformPostTrough', 1.0, 'ACGBinSize', 0.001, 'ACGLag', 0.05, 'ACGSmoothing', 1.0), ...
    'pu', struct('ACGWeight', 2, 'WaveformWeight', 0.5), 'grp', false, 'ref', false);
cfgs{4} = struct('name', 'trim', 'ph', struct('WaveformEdgeMode', "trim", 'ACGSmoothing', 0, 'WaveformTargetSamplingRate', 60000, ...
    'WaveformPostTrough', 1.0, 'ACGBinSize', 0.001, 'ACGLag', 0.05), 'pu', [], 'grp', true, 'ref', false);
cfgs{5} = struct('name', 'featsel', 'ph', struct('WaveformTargetSamplingRate', 60000, 'ACGBinSize', 0.001, 'ACGLag', 0.05, 'ACGSmoothing', 0.5), ...
    'pu', struct('FeatureSelection', true), 'grp', true, 'ref', false);

R = struct();
R.wf = wf; R.sr = sr; R.groups = cellstr(groups); R.is_ref = is_ref; R.groups_e = cellstr(groups_e);
R.n = n; R.trains = trains;
for c = 1:numel(cfgs)
    cf = cfgs{c};
    base = CellTypeClassifier.returnDefaultParams();
    ph = base.Harmonization; pu = base.UMAP;
    if ~isempty(cf.ph), f = fieldnames(cf.ph); for i = 1:numel(f), ph.(f{i}) = cf.ph.(f{i}); end, end
    if ~isempty(cf.pu), f = fieldnames(cf.pu); for i = 1:numel(f), pu.(f{i}) = cf.pu.(f{i}); end, end
    ctc = CellTypeClassifier(); ctc.Parameters = struct('Harmonization', ph);
    acg_all = CellTypeClassifier.computeACGs(trains, ph.ACGBinSize, ph.ACGLag);
    acg = acg_all(:, 1:n); wfi = wf(:, 1:n); sri = sr(1:n);
    sm = ph.ACGSmoothing;
    if isstring(sm) && sm == "auto"
        [sigma_ms, info] = selectACGSmoothing(trains(1:n), acg, ph.ACGBinSize, ph.ACGLag);
        o_err = info.error; o_scale = info.scale; o_half = info.sigma_half_ms;
    else
        sigma_ms = double(sm); o_err = []; o_scale = 1; o_half = 0;
    end
    acg_s = smoothACG(acg, sigma_ms / 1000 / ph.ACGBinSize);
    [X_raw, names, aligned, norm_acgs, win] = buildFeatureMatrix(ctc, wfi, acg_s, sri);
    missing = isnan(X_raw);
    group_stats = struct([]); fallback = [];
    if cf.grp
        isr = true(n, 1);
        if cf.ref, isr = is_ref; end
        [X_raw, fallback, group_stats] = zscoreByGroup(X_raw, groups, isr, 20, ConstantAs=NaN);
    end
    if isempty(group_stats)
        cm = mean(X_raw, 1, 'omitnan'); [~, cc] = find(missing); X_raw(missing) = cm(cc);
    else
        X_raw(missing) = 0;
    end
    nf = struct('X_pergroup', X_raw, 'feat_names', names);
    [X_all, np] = computeGlobalNormalization(nf, pu, ph);
    X_fin = applyFeatureGroupWeights(X_all, np.feat_names_trimmed, pu);
    Xe_fin = [];
    try
    acg_e = acg_all(:, n+1:end);
    if sigma_ms > 0, acg_e = smoothACG(acg_e, sigma_ms / 1000 / ph.ACGBinSize); end
    [Xe, ~] = buildFeatureMatrix(ctc, wf(:, n+1:end), acg_e, sr(n+1:end));
    missing_e = isnan(Xe);
    if cf.grp
        [~, ~, iG] = unique(string(groups_e(:)), 'stable');
        for g = 1:max(iG), Xe(iG == g, :) = normalize(Xe(iG == g, :)); end
        Xe(isnan(Xe)) = 0;
    else
        [~, cc] = find(missing_e); Xe(missing_e) = np.mu_global(cc);
    end
    Xe = normalize(Xe, 'center', np.mu_global, 'scale', np.sigma_global);
    Xe(:, np.nan_cols) = []; Xe = Xe ./ np.scale;
    if ~all(np.feature_selection_mask), Xe = Xe(:, np.feature_selection_mask); end
    Xe_fin = applyFeatureGroupWeights(Xe, np.feat_names_trimmed, pu);
    catch ME
    if cf.name ~= "trim", rethrow(ME); end
    end
    s = struct('sigma_ms', sigma_ms, 'acg_s', acg_s, 'aligned', aligned, 'norm_acgs', norm_acgs, ...
        'X_pergroup', nf.X_pergroup, 'X_all', X_all, 'X_fin', X_fin, 'Xe_fin', Xe_fin, ...
        'mu', np.mu_global, 'sd', np.sigma_global, 'nan_cols', double(np.nan_cols), 'scale', np.scale, ...
        'fsel', double(np.feature_selection_mask), 'n_names_all', numel(names), ...
        'win_pre', win.pre_trough_ms, 'win_post', win.post_trough_ms, 'win_n', win.n_samples, ...
        'sel_error', o_err, 'sel_scale', o_scale, 'sel_half', o_half, 'fallback', fallback);
    R.(cf.name) = s;
end
R.norm_const = normalize([1 2; 1 3; 1 5]);
save(outfile, '-struct', 'R', '-v7');
end

function w = wf_short()
t = (1:25)'; w = (-exp(-((t - 8) / 2).^2) + 0.3 * exp(-((t - 14) / 4).^2)) * 100 + 0.2 * randn(25, 1);
end
