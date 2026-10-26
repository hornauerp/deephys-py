function make_spatial_reference(deephys_root, outfile)
% Reference for the spatial feature port: MATLAB DeePhys spatial functions on small
% deterministic synthetic inputs. Usage (from any folder):
%   matlab -batch "make_spatial_reference('E:/Git/DeePhys', 'spatial_reference.mat')"
addpath(genpath(deephys_root));
rng(11);

% Electrode grid (pitch 17.5 um) and units on random electrodes, some sharing one
[cx, cy] = meshgrid((0:39) * 17.5, (0:29) * 17.5);
coords = [cx(:), cy(:)];
n = 30;
ref = randi(size(coords, 1), 1, n);
ref(7) = ref(3);          % two units on one electrode
ids = 100 + (1:n);
units = struct('ReferenceElectrode', num2cell(ref), 'TemplateID', num2cell(ids));
xy = coords(ref, :);
labels = double(rand(1, n) > 0.6) + 1;
labels([4 9]) = NaN;
fr = 0.2 + 5 * rand(n, 1); fr(5) = NaN; fr(8) = 0;
D = squareform(pdist(xy));
W = 0.3 * exp(-D / 150) + 0.02 * randn(n); W = (W + W') / 2;
W(1:n+1:end) = 0;
Wflat = 0.05 * randn(n); Wflat = (Wflat + Wflat') / 2;

% bursts with a latency gradient from the first unit to spike
nb = 12;
[spt, spu] = deal([]);
t_start = 5 + (0:nb-1) * 4; t_end = t_start + 1.5;
for b = 1:nb
    o = randi(n);
    dd = sqrt(sum((xy - xy(o, :)).^2, 2));
    for u = 1:n
        if rand < 0.85
            lat = 0.002 + dd(u) / 400 + 0.01 * rand;   % s
            ns = 1 + randi(3);
            tt = t_start(b) + lat + sort(0.02 * rand(ns, 1));
            spt = [spt; tt]; spu = [spu; repmat(ids(u), ns, 1)]; %#ok<AGROW>
        end
    end
end
[spt, o] = sort(spt); spu = spu(o);

out = struct();
out.xy = xy; out.coords = coords; out.labels = labels; out.fr = fr; out.W = W; out.Wflat = Wflat;
out.ref = ref - 1; out.ids = ids; out.spike_times = spt; out.spike_units = spu;
out.t_start = t_start; out.t_end = t_end;

ft = table(fr, 'VariableNames', {'FiringRate'});
P = struct('NNk', 5, 'RipleyEnable', true, 'RipleyNSurrogates', 0);
[nw, ut] = computeSpatialFeatures(coords, units, labels, ft, P);
out.core_lab = tbl(nw); out.core_lab_unit = tbl(ut);
[nw, ut] = computeSpatialFeatures(coords, units, [], ft, struct('NNk', 3));
out.core_nolab = tbl(nw); out.core_nolab_unit = tbl(ut);
% few units: composition skipped, Ripley skipped
sub = 1:8;
[nw, ut] = computeSpatialFeatures(coords, units(sub), labels(sub), ft(sub, :), struct('RipleyEnable', true, 'RipleyNSurrogates', 0));
out.core_small = tbl(nw); out.core_small_unit = tbl(ut);

cn = struct('STTC', struct('wu', W));
[nw, ut] = computeSpatialConnectivityFeatures(coords, units, cn, labels, struct('NNk', 4));
out.conn_lab = tbl(nw); out.conn_lab_unit = tbl(ut);
[nw, ut] = computeSpatialConnectivityFeatures(coords, units, cn, [], struct());
out.conn_nolab = tbl(nw); out.conn_nolab_unit = tbl(ut);
[nw, ut] = computeSpatialConnectivityFeatures(coords, units, struct('STTC', struct('wu', Wflat)), [], struct());
out.conn_flat = tbl(nw); out.conn_flat_unit = tbl(ut);

bursts = struct('T_start', t_start, 'T_end', t_end);
nw = computeSpatialBurstFeatures(coords, units, bursts, spt, spu, labels, struct());
out.burst_lab = tbl(nw);
nw = computeSpatialBurstFeatures(coords, units, bursts, spt, spu, [], struct('BurstMinUnitsForWavefront', 8));
out.burst_nolab = tbl(nw);
nw = computeSpatialBurstFeatures(coords, units, struct('T_start', [], 'T_end', []), spt, spu, [], struct());
out.burst_none = tbl(nw);

[nw, viz] = computeSpatialEIBalance(coords, units, labels, struct());
out.ei = tbl(nw); out.ei_map = viz.exc_fraction; out.ei_gx = viz.grid_x; out.ei_gy = viz.grid_y;
[nw, ~] = computeSpatialEIBalance(coords, units, labels, struct('KernelBandwidth', 60, 'GridSpacing', 70));
out.ei2 = tbl(nw);

save(outfile, '-struct', 'out', '-v7');
end

function s = tbl(t)
% table -> struct of column vectors (column order kept in the field order)
    if isempty(t) || width(t) == 0, s = struct(); return; end
    s = table2struct(t, 'ToScalar', true);
end
