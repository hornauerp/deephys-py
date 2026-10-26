addpath(genpath('E:\Git\DeePhys\Classes'), genpath('E:\Git\DeePhys\Functions'));
warning('off','all');
out = struct();
% --- group z-score: NaNs, constant column in one group, singleton group, unseen groups
rng(11, 'twister');
g = [repelem(1, 20), repelem(2, 25), repelem(3, 15), 4];
g = g(:);
X = randn(numel(g), 5) .* [1 2 3 0.5 1] + (g == 2) * 3;
X(g == 2, 4) = 7;                       % constant within group 2
X(randperm(numel(X), 10)) = NaN;
X(g == 3, 5) = NaN;                     % all-missing within group 3
Xn = [randn(6, 5); randn(5, 5) + 2; randn(3, 5) * 2; randn(1, 5); randn(2, 5)];
gn = [1 1 2 2 2 2, 5 5 5 5 5, 6 6 6, 7, 4 4]';   % seen, unseen (5, 6), unseen single (7), singleton 4
Xn(1:2, 3) = NaN;
np = NormalizationPipeline({struct('type','group_zscore','params',struct())});
[Xo, np] = np.fit_transform(X, g);
out.gz.X = X; out.gz.g = g; out.gz.Xo = Xo; out.gz.Xn = Xn; out.gz.gn = gn;
out.gz.Xno = np.transform(Xn, gn);
% group z-score where every group is a singleton or only one valid group
g2 = [1 1 1 1 1 1 2 3]'; X2 = randn(8, 3);
np = NormalizationPipeline({struct('type','group_zscore','params',struct())});
[Xo2, np] = np.fit_transform(X2, g2);
out.gz2.X = X2; out.gz2.g = g2; out.gz2.Xo = Xo2; out.gz2.Xn = X2(1:4,:)+1; out.gz2.gn = [1 2 3 9]';
out.gz2.Xno = np.transform(out.gz2.Xn, out.gz2.gn);
% --- global z-score, clip, max-abs with constant, NaN and zero columns
rng(12, 'twister');
X = randn(40, 6) .* [1 10 1 1 100 1] + [0 5 0 0 0 0];
X(:, 3) = 2; X(:, 4) = 0; X(randperm(numel(X), 8)) = NaN; X(:, 6) = X(:,6) * 8; X(3, 1) = 40;
Xn = randn(10, 6) .* [1 10 1 1 100 1] * 1.5; Xn(:, 3) = 2.5; Xn(2, 2) = NaN; Xn(1, 6) = 300;
np = NormalizationPipeline.globalOnly();
[Xo, np] = np.fit_transform(X, []);
out.go.X = X; out.go.Xo = Xo; out.go.Xn = Xn; out.go.Xno = np.transform(Xn, []);
steps = {struct('type','global_zscore','params',struct())};
npa = NormalizationPipeline(steps); [a, npa] = npa.fit_transform(X, []);
out.gl.Xo = a; out.gl.Xno = npa.transform(Xn, []);
steps = {struct('type','max_abs_scale','params',struct())};
npa = NormalizationPipeline(steps); [a, npa] = npa.fit_transform(X, []);
out.ma.Xo = a; out.ma.Xno = npa.transform(Xn, []);
steps = {struct('type','clip','params',struct('range',2))};
npa = NormalizationPipeline(steps); [a, npa] = npa.fit_transform(X, []);
out.cl.Xo = a; out.cl.Xno = npa.transform(Xn, []);
% --- full pipelines
rng(13, 'twister');
g = repelem((1:4)', [20 25 15 30]); cov = double(rand(90,1) > 0.5) + 1;
X = randn(90, 7) + g * 0.8 + (cov == 2) * [2 0 0 0 0 0 0]; X(:, 7) = X(:, 7) * 4;
X(randperm(numel(X), 12)) = NaN;
Xn = randn(14, 7) + 6; gn = [1 1 1 1 1 5 5 5 5 5 5 5 5 5]';
np = NormalizationPipeline.groupThenGlobal();
[Xo, np] = np.fit_transform(X, g);
out.gtg.X = X; out.gtg.g = g; out.gtg.Xo = Xo; out.gtg.Xn = Xn; out.gtg.gn = gn; out.gtg.Xno = np.transform(Xn, gn);
np = NormalizationPipeline.combatThenGlobal();
[Xo, np] = np.fit_transform(X, g, CovariateLabels=cov);
out.ctg.Xo = Xo; out.ctg.cov = cov; out.ctg.Xno = np.transform(Xn, gn);
save('E:\Git\deephys-py\tests\ml\data\normalization_reference.mat', '-struct', 'out', '-v7');
disp('done');
