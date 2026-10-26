function make_composition_reference(out)
% Reference values for composition.py / external.py (run from the MATLAB DeePhys repo with
% Classes and Functions on the path).
rng(7, 'twister');
ref = struct();
pis = [0.5 0.3 0.5]; shifts = [-1 0.5 1.5]; ns_ = [40 200 15];
for k = 1:3
    z = randn(ns_(k), 1) * 2 + shifts(k);
    p = 1 ./ (1 + exp(-z));
    [q, post, it] = adjustClassPrior(p, pis(k));
    ref.(sprintf('adj%d', k)) = struct('p', p, 'pi', pis(k), 'prior', q, 'post', post, 'n_iter', it);
end
p = rand(1, 60); p(5) = NaN; ns = randi(500, 1, 60);
[lab, kept, err] = CellTypeClassifier.selectConfident(p, ns, 0.85, 120);
ref.conf = struct('p', p, 'ns', ns, 'min_p', 0.85, 'min_spikes', 120, 'labels', lab, 'kept', kept, 'err', err);
x = [randn(300, 1) * 0.8 - 2.2; randn(120, 1) * 0.7 + 1.4];
pb = 1 ./ (1 + exp(-x));
[t, info] = CellTypeClassifier.externalCutoff(pb);
ref.cut_bi = struct('p', pb, 't', t, 'dBIC', info.dBIC, 'share', info.inhibitory_share, 'bimodal', info.bimodal);
pu = 1 ./ (1 + exp(-randn(200, 1)));
[t, info] = CellTypeClassifier.externalCutoff(pu);
ref.cut_uni = struct('p', pu, 't', t, 'dBIC', info.dBIC, 'bimodal', info.bimodal);
yt = randi(2, 1, 80); yp = yt; flip = rand(1, 80) < 0.2; yp(flip) = 3 - yp(flip);
yp(3) = NaN; yt(9) = NaN;
st = []; evalc('st = CellTypeClassifier.evaluateLabels(yp, yt);');
ref.eval = struct('yp', yp, 'yt', yt, 'accuracy', st.accuracy, 'cm', st.confusionMatrix, ...
    'per', st.perClassAccuracy, 'nValid', st.nValid, 'nExcluded', st.nExcluded);
N = 60; G = sprand(N, N, 0.08); G = G + G'; G(N, :) = 0; G(:, N) = 0;
seeds = [1 2 3 4 5 6 7]; sy = [1 1 2 2 2 1 2];
[F, unr, ~, it] = CellTypeClassifier.propagateLabels(G, seeds, sy, 500, 1e-9);
ref.prop = struct('G', full(G), 'seeds', seeds, 'sy', sy, 'F', F, 'unreached', unr, 'n_iter', it);
n = 400; grp = repmat((1:8)', n / 8, 1); fr = linspace(0.1, 0.6, 8)';
lab = double(rand(n, 1) < fr(grp)) + 1;
Z = randn(n, 5) + (lab - 1.5) * 1.2 * [1 0.5 0 0 0];
tr = (1:n)'; tr = tr(mod(tr, 3) ~= 0);
[T, post, pp] = estimateClassComposition(Z, tr, lab(tr), "g" + grp, NBoot=50, Seed=3);
ref.comp = struct('Z', Z, 'tr', tr, 'y', lab(tr), 'groups', grp, 'frac', T.Fraction, 'post', post, 'p', pp, ...
    'counted', T.Counted, 'meanp', T.MeanProbability);
save(out, '-struct', 'ref', '-v7');
end
