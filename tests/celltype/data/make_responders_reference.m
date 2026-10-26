% Reference for deephys.celltype.responders. Run from the MATLAB DeePhys root:
%   addpath(genpath('Classes')); addpath(genpath('Functions'));
%   make_responders_reference('responders_reference.mat')
function make_responders_reference(out_file)
rng(11, 'twister');
dur = 200; bin = 10;
inc = [1 1.2 2 4 8 12]; dec = [1 .8 .5 .3 .15 .08]; flat = ones(1, 6);
bump = [1 2 4 3 1.5 1]; small = [1 1.05 1.1 1.2 1.25 1.3];
% unit spec: {base rate, profile over recordings, present recordings ([] = all), quantized}
U1 = {{1, inc, [], 0}, {1.5, inc, [], 0}, {.8, inc, [], 0}, {3, dec, [], 0}, {4, dec, [], 0}, ...
      {1, flat, [], 0}, {2, flat, [], 0}, {1.5, bump, [], 0}, {0, flat, [], 0}, {2, small, [], 0}, ...
      {1, inc, [1 3 4 6], 0}, {0, flat, [], 1}, {1, inc, [1 4 6], 0}, {.5, flat, [], 0}, {1, flat, [], 0}, {3, flat, [], 0}};
inc8 = [1 1.2 2 4 6 8 10 1]; dec8 = [1 .8 .5 .3 .3 .2 .1 1]; fl8 = ones(1, 8);
U2 = {{1, inc8, [], 0}, {2, inc8, [], 0}, {3, dec8, [], 0}, {2, dec8, [], 0}, {1, fl8, [], 0}, {2, fl8, [], 0}, ...
      {1.5, fl8, [], 0}, {1, fl8, [], 0}, {0.8, inc8, [], 0}, {2.5, fl8, [], 0}, {0, fl8, [], 0}, {1, fl8, [], 0}};
inc3 = [1 2 6]; dec3 = [1 .5 .15]; fl3 = ones(1, 3);
U3 = {{1, inc3, [], 0}, {2, inc3, [], 0}, {1.5, inc3, [], 0}, {3, dec3, [], 0}, {4, dec3, [], 0}, {1, fl3, [], 0}, ...
      {2, fl3, [], 0}, {1.5, fl3, [], 0}, {1, fl3, [], 0}, {2.5, fl3, [], 0}, {0, fl3, [], 0}, {1, fl3, [], 0}};
U4 = cell(1, 24); for k = 1:24, U4{k} = {0.4 + 0.15 * k, flat, [], 0}; end
cult = {"C1", [0 .1 .3 1 3 10], [1 1 1.1 1.3 1.6 2], 1, U1; ...
        "C2", [0 .1 .3 1 1 3 10 Inf], ones(1, 8), 1, U2; ...
        "C3", [0 1 10], ones(1, 3), 1, U3; ...
        "C4", [0 .1 .3 1 3 10], [1 1 1 1.1 1.2 1.3], 0, U4};

uds = UnitData.empty(); ut_uid = strings(0, 1); ut_rid = strings(0, 1);
meta = table(); spk = {}; sp_uid = {}; sp_rid = {};
for c = 1:size(cult, 1)
    [name, doses, gain, construct, units] = cult{c, :};
    nR = numel(doses);
    for r = 1:nR
        meta = [meta; table(name + "_r" + r, name, "2024-01-01", doses(r), construct, ...
            'VariableNames', {'RecordingID', 'ChipID', 'PlatingDate', 'Concentration', 'Construct'})]; %#ok<AGROW>
    end
    for k = 1:numel(units)
        s = units{k}; uid = name + "u" + k;
        present = s{3}; if isempty(present), present = 1:nR; end
        for r = present
            rate = s{1} * s{2}(r) * gain(r);
            if s{4}
                nn = [20 20 20 40 40 40 40 40]; nn = nn(r); t = linspace(0, dur, nn + 2)'; t = t(2:end-1);
            else
                nn = poissrnd(rate * dur); t = sort(rand(nn, 1) * dur);
            end
            ud = UnitData(k, 1, t, zeros(10, 1), name + "_r" + r, 20000, dur);
            ud.UnitID = uid;
            uds(end+1) = ud; %#ok<AGROW>
            ut_uid(end+1, 1) = uid; ut_rid(end+1, 1) = name + "_r" + r; %#ok<AGROW>
            spk{end+1} = t; sp_uid{end+1} = char(uid); sp_rid{end+1} = char(name + "_r" + r); %#ok<AGROW>
        end
    end
end
fs = FeatureStore();
fs.UnitTable = table(ut_uid, ut_rid, 'VariableNames', {'UnitID', 'RecordingID'});
fs.MetadataTable = meta;

ref = struct();
ref.spikes = spk; ref.spike_unit = sp_uid; ref.spike_rec = sp_rid;
ref.meta_rec = cellstr(meta.RecordingID); ref.meta_culture = cellstr(meta.ChipID);
ref.meta_dose = meta.Concentration; ref.meta_construct = meta.Construct;
ref.dur = dur; ref.bin = bin;

function out = run(prm)
    ctc = CellTypeClassifier(fs, uds, struct());
    ctc.Parameters.Bootstrap.BinSize = bin;
    ctc.Parameters.UMAP.GroupingVar = "Concentration";
    f = fieldnames(prm);
    for i = 1:numel(f), ctc.Parameters.Bootstrap.(f{i}) = prm.(f{i}); end
    evalc('ctc.identifyResponsiveUnits()');
    out.unit = cellstr(ut_uid); out.rec = cellstr(ut_rid);
    out.resp = double(ctc.ResponsiveUnitIdx(:)); out.strength = ctc.ResponsiveStrength(:);
    out.direction = cellstr(ctc.ResponsiveUnitDirection(:));
    d = ctc.ResponsivenessDetail;
    out.fr_matrix = d.fr_matrix; out.fr_units = cellstr(d.unit_ids); out.fr_dose = d.dose_values;
    if isfield(d, 'calibration')
        T = d.calibration_table;
        out.table = struct('unit', {cellstr(T.UnitID)}, 'culture', {cellstr(T.Culture)}, 'fr0', T.FR0, ...
            'frhigh', T.FRhigh, 'lfc', T.LFC, 'lfcc', T.LFCc, 'p', T.p);
        out.info = d.calibration;
    end
end

% stages 1+2 only: ConfirmationAlpha = 2 makes the Normal upper bound -Inf
ref.s12_increase = run(struct('ConfirmationAlpha', 2, 'Direction', "increase"));
ref.s12_both = run(struct('ConfirmationAlpha', 2, 'Direction', "both"));
% default thresholds (the MATLAB bootstrap is unseeded)
ref.full_increase = run(struct('Direction', "increase"));
ref.full_decrease = run(struct('Direction', "decrease"));
ref.full_both = run(struct('Direction', "both"));
% control-calibrated
ref.cal = run(struct('GroundTruthMethod', "control_calibrated", 'ControlFilter', {{'Construct', 0}}, 'Direction', "both"));
ref.cal_fdr = run(struct('GroundTruthMethod', "control_calibrated", 'ControlFilter', {{'Construct', 0}}, ...
    'Direction', "both", 'TargetFDR', 0.2));

% bootstrap function on C1 baseline vs max dose, many iterations
ud_rid = string({uds.RecordingID}); ud_uid = string({uds.UnitID});
ids = unique(ud_uid(startsWith(ud_uid, "C1u")), 'stable');
pi_ = []; po_ = []; kept = strings(0, 1);
for u = ids
    a = find(ud_uid == u & ud_rid == "C1_r1", 1); b = find(ud_uid == u & ud_rid == "C1_r6", 1);
    if ~isempty(a) && ~isempty(b), pi_(end+1) = a; po_(end+1) = b; kept(end+1, 1) = u; end %#ok<AGROW>
end
pre_mat = CellTypeClassifier.binnedSpikeMatrix(uds(pi_), [0 dur], bin);
post_mat = CellTypeClassifier.binnedSpikeMatrix(uds(po_), [0 dur], bin);
ref.boot_units = cellstr(kept); ref.pre_mat = pre_mat; ref.post_mat = post_mat;
warning('off', 'all');
for nc = [0 1]
    r = bootstrapFiringRateResponse(pre_mat, post_mat, 20000, 1e-3, 'UnitWisePermutation', true, 'NetworkCorrection', logical(nc));
    ref.("boot_nc" + nc) = struct('increase', r.increase(:), 'decrease', r.decrease(:), 'p', r.p_values(:), 'strength', r.strength(:));
end
% Normal-null decision on given null vectors
nulls = randn(6, 1000) .* [1; 2; .5; 3; 1; 1] + [0; .1; 0; 0; 0; 0];
emp = [3.5; -0.9; 0.2; 12; -4; 0.3];
pv = nan(6, 1); upper = pv; lower = pv;
for u = 1:6
    pd = fitdist(nulls(u, :)', 'Normal'); a = 1e-3;
    upper(u) = icdf(pd, 1 - a / 2); lower(u) = icdf(pd, a / 2);
    pv(u) = 2 * min(cdf(pd, emp(u)), 1 - cdf(pd, emp(u)));
end
ref.nulls = nulls; ref.emp = emp; ref.null_p = pv; ref.null_upper = upper; ref.null_lower = lower;
% Spearman with ties and a constant column
x = [0 1 1 3 5 10]'; y = [2 2 3 5 5 9; 1 1 1 1 1 1; 9 7 7 3 2 2; 1 5 2 6 3 4]';
ref.sp_x = x; ref.sp_y = y; ref.sp_rho = corr(x, y, 'Type', 'Spearman');
save(out_file, '-struct', 'ref');
end
