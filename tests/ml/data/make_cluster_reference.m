% Reference values for tests/ml/test_reduce.py and test_cluster.py.
% Run:  matlab -batch "run('tests/ml/data/make_cluster_reference.m')"  (from the repository root)
rng(21, 'twister');
out = struct();
% --- PCA: scores / explained variance, tall and wide matrices
X = randn(40, 6) .* [3 2 1 1 0.5 0.2] + [1 0 0 5 0 0];
X(:, 3) = X(:, 1) * 0.5 + 0.1 * randn(40, 1);
[coeff, score, latent, ~, explained] = pca(X);
out.pca.X = X; out.pca.coeff = coeff; out.pca.score = score; out.pca.latent = latent; out.pca.explained = explained;
Xw = randn(8, 12);
[coeffw, scorew, ~, ~, explainedw] = pca(Xw);
out.pcaw.X = Xw; out.pcaw.score = scorew; out.pcaw.explained = explainedw;
% --- overlapping blobs: single-linkage clusterdata, silhouette criterion of a fixed label matrix
rng(22, 'twister');
centres = [0 0 0; 2 1 0; 1 3 1];
P = [];
for c = 1:3
    P = [P; centres(c, :) + 0.9 * randn(30, 3)]; %#ok<AGROW>
end
out.messy.X = P;
Z = linkage(P, 'single');
Y = zeros(size(P, 1), 10);
for k = 1:10
    if k == 1
        Y(:, k) = 1;
    else
        Y(:, k) = cluster(Z, 'maxclust', k);
    end
end
out.messy.Y = Y;
ev = evalclusters(P, Y, 'silhouette');
out.messy.crit = ev.CriterionValues;
out.messy.optimalK = ev.OptimalK;
for k = 2:6
    out.messy.(sprintf('cd%d', k)) = clusterdata(P, k);
end
% --- well separated blobs: partitions found by every method (compared up to relabelling)
rng(23, 'twister');
centres = [0 0; 8 0; 0 8; 8 8];
B = []; truth = [];
for c = 1:4
    B = [B; centres(c, :) + randn(25, 2)]; truth = [truth; c * ones(25, 1)]; %#ok<AGROW>
end
out.blobs.X = B; out.blobs.truth = truth;
out.blobs.kmeans = kmeans(B, 4, 'Replicates', 5);
out.blobs.hier = clusterdata(B, 4);
out.blobs.spectral = spectralcluster(B, 4);
out.blobs.gmm = cluster(fitgmdist(B, 4, 'Replicates', 5), B);
% --- confusion-matrix purity on fixed labels
gt = [1 1 1 1 2 2 2 2 3 3 3 3]';
pr = [1 1 2 1 2 2 2 3 3 3 3 1]';
cm = confusionmat(gt, pr);
out.purity.gt = gt; out.purity.pred = pr; out.purity.value = sum(max(cm)) / length(pr);
save(fullfile(fileparts(mfilename('fullpath')), 'cluster_reference.mat'), '-struct', 'out');
