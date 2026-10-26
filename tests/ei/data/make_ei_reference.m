function make_ei_reference(outfile)
% Reference for the burst-event E/I port (synthetic bursting E and I populations, fixed seed).
%
%   matlab -batch "make_ei_reference('ei_reference.mat')"
%
% Bursts are given explicitly (no detection), so every deterministic output is reproducible.
% Random-null columns (NullMedian ...) are saved with many draws for a statistical comparison.
% Superburst ids are saved as MATLAB has them (1-based, 0 = none).
if nargin < 1, outfile = fullfile(fileparts(mfilename('fullpath')), 'ei_reference.mat'); end
root = getenv('DEEPHYS_MATLAB_ROOT'); if isempty(root), root = 'E:\Git\DeePhys'; end
run(fullfile(root, 'startup.m'));
rng(11, 'twister');

R = struct();

% ---- main recording: 30 units (1-20 E, 21-28 I, 29 silent E, 30 unlabelled) ----------------
dur = 130; U = 30;
labels = [ones(1, 20), 2 * ones(1, 8), 1, NaN];
nb = 26;
on = 3 + cumsum(3.5 + 2 * rand(1, nb)); on = on(on < dur - 2);
nb = numel(on);
bd = 0.3 + 0.25 * rand(1, nb);
off = on + bd; pk = on + (0.3 + 0.2 * rand(1, nb)) .* bd;
sb = zeros(1, nb); sb(5:9) = 1; sb(15:18) = 2;
[st, su] = simulate(U, labels, dur, on, off, pk, [29]);
st = [st; dur + 1]; su = [su; 1];                       % one spike beyond the recording
[st, o] = sort(st); su = su(o);
bursts = struct('Onset', on, 'Offset', off, 'T_peak', pk, 'Superburst', sb);
bursts_nan = bursts; bursts_nan.Onset(12) = NaN;        % one burst without an onset
R.main = pack(st, su, labels, bursts_nan, dur);
rng(12);
R.main.ei = packEI(burstEIMetrics(st, su, labels, bursts_nan, dur, NNull=1000, Seed=1));
R.main.ei_opts = packEI(burstEIMetrics(st, su, labels, bursts_nan, dur, PreWindow=0.2, PostWindow=0.25, ...
    Margin=0.3, BinSize=0.02, Window=[-1 1.2], SmoothBins=4, LeadWindow=[-0.4 0.1], MinWindow=[-0.1 0.2], ...
    TerminalWindow=[-0.1 0.3], AfterWindow=[0.05 0.25], MinBetween=5, NNull=20, NullStrata=3, ...
    MinInnerBursts=4, MinUnits=2, MinBursts=4));
bursts_few = struct('Onset', on(1:3), 'Offset', off(1:3), 'T_peak', pk(1:3));
R.main.ei_invalid = packEI(burstEIMetrics(st, su, labels, bursts_few, dur, NNull=10));

T = burstUnitTiming(st, su, bursts_nan, dur, NUnits=U);
R.main.timing = packTiming(T);
T = burstUnitTiming(st, su, bursts_nan, dur, PreWindow=0.5, PostWindow=0.2, NUnits=U + 3);
R.main.timing_opts = packTiming(T);

groups = struct('All', true(1, U), 'E', labels == 1, 'I', labels == 2);
R.main.rhythm = packRhythm(burstRhythm(st, su, groups, bursts_nan, Pairs={["E", "I"]; ["I", "E"]}));
R.main.rhythm_opts = packRhythm(burstRhythm(st, su, groups, bursts_nan, BinSize=0.004, SmoothSigma=0.04, ...
    LockedWindow=[-0.2 0.4], FreqLags=[0.03 0.25], SharedWindow=0.3, NShift=10, Band=[4 40], NFFT=512, ...
    MinBursts=8, Pairs={["E", "I"]}));
few = struct('E', labels == 1, 'I', (1:U) == 21 | (1:U) == 22);
R.main.rhythm_few = packRhythm(burstRhythm(st, su, few, bursts_nan, Pairs={["E", "I"]}));

[nt, ut] = computeCellTypeBurstEI(st, su, labels, bursts_nan, dur, NNull=1000, Seed=1);
R.main.ct = packCT(nt, ut);

% ---- frequent bursts: no interburst reference, too few inner bursts --------------------------
rng(21);
dur = 40; U = 24; labels = [ones(1, 16), 2 * ones(1, 8)];
nb = 22; on = 1 + (0:nb - 1) * 1.6 + 0.1 * rand(1, nb); off = on + 0.4; pk = on + 0.15 + 0.05 * rand(1, nb);
sb = zeros(1, nb); sb(3:4) = 1;
[st, su] = simulate(U, labels, dur, on, off, pk, []);
bursts = struct('Onset', on, 'Offset', off, 'T_peak', pk, 'Superburst', sb);
R.freq = pack(st, su, labels, bursts, dur);
R.freq.ei = packEI(burstEIMetrics(st, su, labels, bursts, dur, NNull=500, Seed=1));
[nt, ut] = computeCellTypeBurstEI(st, su, labels, bursts, dur, NNull=500, Seed=1);
R.freq.ct = packCT(nt, ut);
R.freq.timing = packTiming(burstUnitTiming(st, su, bursts, dur, NUnits=U));

save(outfile, '-struct', 'R', '-v7');
end

% ===========================================================================================
function [st, su] = simulate(U, labels, dur, on, off, pk, silent)
st = cell(U, 1); su = cell(U, 1);
for u = 1:U
    if ismember(u, silent), st{u} = zeros(0, 1); su{u} = zeros(0, 1); continue; end
    isI = labels(u) == 2;
    if isI, r = 1 + 7 * rand; pp = 0.8; else, r = 0.3 + 2.7 * rand; pp = 0.9; end
    n = max(round(r * dur + sqrt(r * dur) * randn), 0);
    t = dur * rand(n, 1);
    for b = 1:numel(on)
        if rand > pp, continue; end
        k = 1 + floor(4 * rand);
        if isI
            t = [t; pk(b) - 0.06 + 0.05 * randn(k, 1)]; %#ok<AGROW>
            if rand < 0.5, t = [t; pk(b) + 0.12 + 0.02 * randn(2, 1)]; end %#ok<AGROW>
        else
            t = [t; pk(b) + 0.04 * randn(k, 1)]; %#ok<AGROW>
        end
    end
    t = t(t >= 0 & t < dur);
    st{u} = t; su{u} = u * ones(numel(t), 1);
end
st = vertcat(st{:}); su = vertcat(su{:});
[st, o] = sort(st); su = su(o);
end

function s = pack(st, su, labels, bursts, dur)
s = struct('st', st, 'su', su, 'labels', labels, 'on', bursts.Onset, 'off', bursts.Offset, ...
    'pk', bursts.T_peak, 'sb', bursts.Superburst, 'dur', dur);
end

function s = packEI(R)
M = R.Metrics;
s = struct('valid', R.Valid, 'names', {cellstr(M.Metric)'}, 'value', M.Value', 'null_median', M.NullMedian', ...
    'null_low', M.NullLow', 'null_high', M.NullHigh', 'p_lower', M.PLower', 'p_upper', M.PUpper', ...
    'n_bursts', R.NBursts, 'n_i', R.NI, 'n_e', R.NE, 'n_inner', R.NInnerBursts);
if R.Valid
    s.rates = R.Rates{:, :};
    for f = ["Onset", "Peak", "Offset"]
        t = R.Traces.(f);
        s.("tr_" + f) = [t.Time; t.I; t.E; t.IE; t.IENullLow; t.IENullHigh];
    end
    s.units = R.Units{:, :};
end
end

function s = packTiming(T)
s = struct('names', {T.Properties.VariableNames}, 'values', T{:, :});
end

function s = packRhythm(R)
L = R.Locked; S = R.Shared;
s = struct('locked_group', {cellstr(L.Group)'}, 'locked', L{:, 2:end}, ...
    'shared_pair', {cellstr(S.Pair)'}, 'shared', S{:, 2:end});
g = fieldnames(R.Traces); s.trace_groups = g';
for k = 1:numel(g)
    s.("trace_" + g{k}) = [R.Traces.(g{k}).Time; R.Traces.(g{k}).Mean; R.Traces.(g{k}).Fast];
end
s.freq = R.Spectra.Freq';
fn = fieldnames(R.Spectra); fn = fn(~strcmp(fn, 'Freq')); s.spec_names = fn';
for k = 1:numel(fn)
    s.("spec_" + fn{k}) = [real(R.Spectra.(fn{k}))'; imag(R.Spectra.(fn{k}))'];
end
end

function s = packCT(nt, ut)
s = struct('net_names', {nt.Properties.VariableNames}, 'net', nt{:, :}, ...
    'unit_names', {ut.Properties.VariableNames}, 'unit', ut{:, :});
end
