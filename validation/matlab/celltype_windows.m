function celltype_windows(windows_csv, out_dir, deephys_root, opts)
% CELLTYPE_WINDOWS  MATLAB DeePhys default cell-type path on windows of parent sortings.
%
%   celltype_windows(windows_csv, out_dir, deephys_root, Name=Value) reads windows_csv (one
%   row per recording: well_id, parent, segment, start_frame, end_frame and metadata columns),
%   cuts each window from its parent sorting in memory (nothing is written next to the
%   sortings), runs QC and the unit features per window and then the default
%   CellTypeClassifier path: identifyResponsiveUnits on the candidate cultures,
%   discardSegmentUnits, generateTrainLabels, classifyUnits, estimateComposition and, with a
%   validation filter, validateIndependentResponders. Writes to out_dir:
%     matlab_units.csv       per baseline unit: UnitID, RecordingID, well_id, unit_id
%                            (TemplateID - 1 = deephys unit_id), responsive, seed (2/1/0),
%                            label, p_inhibitory, label_composition
%     matlab_validation.csv  validation units: UnitID, Culture, ExpectedInhibitory, PInhibitory
%     matlab_summary.json    fractions, seeds, validation AUC with its CI
%
%   Options: CultureColumn ("culture"; also the normalisation group), DoseColumn
%   ("concentration"), FilterColumn (metadata column of the culture groups), Candidate,
%   Control, Validation (its values), RNGSeed (42), Strict (true: units Bombcell calls good and
%   Kilosort labels good, as deephys's cell-type step by default; false: Bombcell types 1 and 2).
%   The UMAP embedding (Java) is not computed; the classification does not use it. Units and
%   features are cached per well in out_dir/wells and in out_dir/matlab_features.mat;
%   delete them to recompute.
arguments
    windows_csv
    out_dir
    deephys_root
    opts.CultureColumn (1,1) string = "culture"
    opts.DoseColumn (1,1) string = "concentration"
    opts.FilterColumn (1,1) string = "construct"
    opts.Candidate = 1
    opts.Control = 0
    opts.Validation = []
    opts.RNGSeed (1,1) double = 42
    opts.Strict (1,1) logical = true
end
addpath(genpath(fullfile(deephys_root, 'Classes')), genpath(fullfile(deephys_root, 'Functions')), ...
    genpath(fullfile(deephys_root, 'Toolboxes')));
if ~isfolder(out_dir), mkdir(out_dir); end
W = readtable(windows_csv, 'TextType', 'string', 'Delimiter', ',');
meta_cols = setdiff(string(W.Properties.VariableNames), ["well_id", "parent", "segment", "start_frame", "end_frame"]);
p = RecordingProcessor.returnDefaultParams();
p.Analyses.Catch22 = false;
p.QC.Bombcell.Enable = true;
p.QC.Bombcell.AcceptedTypes = [1 2];
if opts.Strict
    p.QC.Bombcell.AcceptedTypes = 1;
    p.QC.KSLabel.Enable = true;
end
cache = fullfile(out_dir, 'matlab_features.mat');
procs = RecordingProcessor.empty(1, 0);
t0 = tic;
wells = unique(W.well_id, 'stable');
if isfile(cache), wells = strings(0, 1); end
well_dir = fullfile(out_dir, 'wells');   % one file per well: a rerun resumes
if ~isfolder(well_dir), mkdir(well_dir); end
for w = 1:numel(wells)
    rows = W(W.well_id == wells(w), :);
    wf = fullfile(well_dir, wells(w) + ".mat");
    if isfile(wf)
        s = load(wf, 'wp'); procs = [procs, s.wp]; %#ok<AGROW>
        continue
    end
    for attempt = 1:3   % reads from network shares can fail transiently
        try
            wp = windowProcessors(rows, p, meta_cols);
            break
        catch ME
            if attempt == 3, rethrow(ME); end
            fprintf('%s: %s; retrying\n', wells(w), ME.message);
            pause(30);
        end
    end
    save(wf, 'wp', '-v7.3');
    procs = [procs, wp]; %#ok<AGROW>
    fprintf('%s: %d windows (%.0f s)\n', wells(w), height(rows), toc(t0));
end
if isfile(cache)
    load(cache, 'store', 'ud');
else
    store = FeatureStore.fromProcessors(procs);
    ud = [procs.Units];
    save(cache, 'store', 'ud', '-v7.3');
end

params = struct();
params.CultureKeys = opts.CultureColumn;
params.UMAP.GroupingVar = char(opts.DoseColumn);
params.UMAP.GroupingValues = 0;
params.UMAP.NormalizationVar = char(opts.CultureColumn);
params.Bootstrap.Direction = 'increase';
params.Bootstrap.ControlFilter = {char(opts.FilterColumn), opts.Control};
params.RNGSeed = opts.RNGSeed;
params.UMAP.ComputeEmbedding = false;
ctc = CellTypeClassifier(store, ud, params);
ctc.identifyResponsiveUnits({char(opts.FilterColumn), opts.Candidate});
ctc.discardSegmentUnits();
ctc.generateTrainLabels();
ctc.classifyUnits();
C = ctc.estimateComposition();

U = ctc.UnitDataArray;
n = numel(U);
lab = ctc.UnitLabels(:); conf = ctc.UnitConfidence(:);
p_inh = conf; p_inh(lab == 1) = 1 - conf(lab == 1);
nf = ctc.NormalizedFeatures;
a2u = (1:n)';
if isfield(nf, 'all_to_unique') && ~isempty(nf.all_to_unique), a2u = nf.all_to_unique(:); end
tl = ctc.TrainLabels;
yu = zeros(nf.n_unique, 1);
yu(tl.sorted_train_ids) = tl.sorted_y_train;
rec = string({U.RecordingID})';
T = table(string({U.UnitID})', rec, extractBefore(rec, regexpPattern("_s\d+$")), [U.TemplateID]' - 1, ...
    ctc.ResponsiveUnitIdx(:), yu(a2u), lab, p_inh, ctc.Composition.Labels(:), ...
    'VariableNames', {'UnitID', 'RecordingID', 'well_id', 'unit_id', 'responsive', 'seed', ...
    'label', 'p_inhibitory', 'label_composition'});
writetable(T, fullfile(out_dir, 'matlab_units.csv'));

S = struct('units', n, 'fraction', mean(lab == 2, 'omitnan'), ...
    'fraction_composition', mean(ctc.Composition.Labels(:) == 2, 'omitnan'), ...
    'seeds_inhibitory', sum(tl.sorted_y_train == 2), 'seeds_excitatory', sum(tl.sorted_y_train == 1), ...
    'composition_per_culture', C.Fraction(:)', 'runtime_s', toc(t0));
if ~isempty(opts.Validation)
    v = ctc.validateIndependentResponders({char(opts.FilterColumn), opts.Validation}, NBoot=1000);
    writetable(v.units, fullfile(out_dir, 'matlab_validation.csv'));
    S.validation_auc = v.AUC; S.validation_auc_ci = v.AUC_CI;
    S.validation_n_inh = v.n_expected_inh; S.validation_n_exc = v.n_expected_exc;
    S.frac_inh_expected_inh = v.frac_inh_expected_inh; S.frac_inh_expected_exc = v.frac_inh_expected_exc;
end
fid = fopen(fullfile(out_dir, 'matlab_summary.json'), 'w');
fprintf(fid, '%s', jsonencode(S, PrettyPrint=true));
fclose(fid);
disp(S)
end

function wp = windowProcessors(rows, p, meta_cols)
% QC and unit features of each window of one parent sorting, cut in memory.
parent = char(rows.parent(1));
sd0 = SpikeData.fromKilosort(parent);
fs = sd0.SamplingRate;
frames = round(sd0.SpikeTimes * fs);
wp = RecordingProcessor.empty(1, 0);
for r = 1:height(rows)
    sd = sd0;
    keep = frames >= rows.start_frame(r) & frames < rows.end_frame(r);
    sd.SpikeTimes = (frames(keep) - rows.start_frame(r)) / fs;
    sd.SpikeUnits = sd0.SpikeUnits(keep);
    sd.Duration = double(rows.end_frame(r) - rows.start_frame(r)) / fs;
    sd.ParentPath = string(parent);
    sd.RecordingID = sprintf('%s_s%d', rows.well_id(r), rows.segment(r));
    m = struct('WellID', char(rows.well_id(r)), 'Segment', rows.segment(r), 'InputPath', parent);
    for c = meta_cols
        m.(c) = rows.(c)(r);
    end
    sd.Metadata = m;
    proc = RecordingProcessor(sd, p);
    evalc('proc.runQC();');
    evalc('proc.computeUnitFeatures(["ActivityFeatures", "WaveformFeatures", "ACG"]);');
    wp(end + 1) = proc; %#ok<AGROW>
end
end
