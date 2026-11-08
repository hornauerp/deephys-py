function deephys_windows(windows_csv, out_dir, deephys_root, opts)
% DEEPHYS_WINDOWS  MATLAB DeePhys features on windows of parent Kilosort sortings.
%
%   deephys_windows(windows_csv, out_dir, deephys_root) runs RecordingProcessor.runAll on
%   each row of windows_csv (columns case_id, parent, start_frame, end_frame): the parent
%   sorting is read once, spikes in [start_frame, end_frame) are cut in memory, and QC
%   uses the whole parent sorting as rate reference, as deephys import does. Nothing is
%   written next to the sortings. Per case, out_dir gets
%     <case>_units.csv       unit features (TemplateID 0-based = deephys unit_id;
%                            per-bin waveform and ACG columns left out)
%     <case>_network.csv     network features
%     <case>_unit_ids.csv    row/column order of the matrices
%     <case>_ccg_bd.csv      CCG links
%     <case>_sttc_<f>.csv    square STTC matrices
%     <case>_bursts.csv      burst start / end (s)
%   Cases whose units file exists are skipped.
%
%   Options (name-value): Bombcell (true; accepted unit types 1 and 2), STTCSurrogates (100),
%   SmallWorldIterations (10; the measure is stochastic and is compared only loosely).
arguments
    windows_csv
    out_dir
    deephys_root
    opts.Bombcell (1,1) logical = true
    opts.STTCSurrogates (1,1) double = 100
    opts.SmallWorldIterations (1,1) double = 10
end
addpath(genpath(fullfile(deephys_root, 'Classes')), genpath(fullfile(deephys_root, 'Functions')), ...
    genpath(fullfile(deephys_root, 'Toolboxes')));
if ~isfolder(out_dir), mkdir(out_dir); end
W = readtable(windows_csv, 'TextType', 'string', 'Delimiter', ',');
p = RecordingProcessor.returnDefaultParams();
p.QC.Bombcell.Enable = opts.Bombcell;
p.QC.Bombcell.AcceptedTypes = [1 2];
p.STTC.N_Surrogates = opts.STTCSurrogates;
p.GraphFeatures.SmallWorldnessIterations = opts.SmallWorldIterations;

parents = unique(W.parent, 'stable');
for k = 1:numel(parents)
    rows = W(W.parent == parents(k), :);
    todo = ~arrayfun(@(c) isfile(fullfile(out_dir, c + "_units.csv")), rows.case_id);
    if ~any(todo), continue, end
    sd0 = SpikeData.fromKilosort(char(parents(k)));
    fs = sd0.SamplingRate;
    frames = round(sd0.SpikeTimes * fs);
    for r = find(todo)'
        t0 = tic;
        c = rows.case_id(r);
        sd = sd0;
        keep = frames >= rows.start_frame(r) & frames < rows.end_frame(r);
        sd.SpikeTimes = (frames(keep) - rows.start_frame(r)) / fs;
        sd.SpikeUnits = sd0.SpikeUnits(keep);
        sd.Duration = double(rows.end_frame(r) - rows.start_frame(r)) / fs;
        sd.ParentPath = parents(k);
        proc = RecordingProcessor(sd, p);
        proc.runAll();
        write_case(proc, fullfile(out_dir, char(c)));
        fprintf('%s: %d units, %.0f s\n', c, numel(proc.Units), toc(t0));
    end
end
end

function write_case(proc, prefix)
tid = [proc.Units.TemplateID]' - 1;
writematrix(tid, [prefix '_unit_ids.csv']);
U = proc.UnitFeatureTable;
if ~isempty(U)
    wide = matches(string(U.Properties.VariableNames), regexpPattern("(Waveform|ACG|Parent_ACG)\d+"));
    U = U(:, ~wide);
    U.TemplateID = tid;
end
writetable(U, [prefix '_units.csv']);
writetable(proc.NetworkFeatureTable, [prefix '_network.csv']);
C = proc.Connectivity;
if isstruct(C) && isfield(C, 'CCG') && isfield(C.CCG, 'bd')
    writematrix(double(C.CCG.bd), [prefix '_ccg_bd.csv']);
end
if isstruct(C) && isfield(C, 'STTC')
    f = fieldnames(C.STTC);
    for k = 1:numel(f)
        v = C.STTC.(f{k});
        if (isnumeric(v) || islogical(v)) && ismatrix(v) && all(size(v) == numel(tid)) && numel(tid) > 1
            writematrix(double(v), sprintf('%s_sttc_%s.csv', prefix, f{k}));
        end
    end
end
B = proc.Bursts;
if isstruct(B) && isfield(B, 'T_start')
    writetable(table(B.T_start(:), B.T_end(:), 'VariableNames', {'T_start', 'T_end'}), [prefix '_bursts.csv']);
end
end
