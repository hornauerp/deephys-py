function run_ref(sp)
warning('off', 'all');
nrep = 20;
out = struct();
A = load(fullfile(sp, 'A.mat')); D = load(fullfile(sp, 'D.mat'));
C = load(fullfile(sp, 'C.mat')); E = load(fullfile(sp, 'E.mat'));
tab = @(X) array2table(X, 'VariableNames', "x" + (1:size(X, 2)));

out.A_rf  = clf_runs(tab(A.X), A.y, A.g, 'rf', 'empirical', nrep);
out.A_svm = clf_runs(tab(A.X), A.y, A.g, 'svm', 'empirical', nrep);
out.A_knn = clf_runs(tab(A.X), A.y, A.g, 'knn', 'empirical', nrep);
out.D_rf_emp = clf_runs(tab(D.X), D.y, D.g, 'rf', 'empirical', nrep);
out.D_rf_uni = clf_runs(tab(D.X), D.y, D.g, 'rf', 'uniform', nrep);
out.D_svm_uni = clf_runs(tab(D.X), D.y, D.g, 'svm', 'uniform', nrep);
out.C_rf  = reg_runs(tab(C.X), C.y, C.g, 'rf', nrep);
out.C_svm = reg_runs(tab(C.X), C.y, C.g, 'svm', nrep);
out.C_knn = reg_runs(tab(C.X), C.y, C.g, 'knn', nrep);

% importance: ungrouped OOB (E) and grouped held-out fold (A)
imp_oob = zeros(5, 8); imp_test = zeros(5, 8);
for s = 1:5
    o = struct('Algorithm', 'rf', 'Seed', s, 'ImportanceMethod', "oob");
    r = Classifier.classify(tab(E.X), E.y, o);
    imp_oob(s, :) = fold_importance(r, 8);
    o = struct('Algorithm', 'rf', 'Seed', s, 'CVGroups', A.g, 'ImportanceMethod', "test");
    r = Classifier.classify(tab(A.X), A.y, o);
    imp_test(s, :) = fold_importance(r, 8);
end
out.imp_oob = imp_oob; out.imp_test = imp_test;
save(fullfile(sp, 'matlab_ref.mat'), '-struct', 'out');
end

function m = fold_importance(r, F)
T = ClassificationResult.summarizeImportance(r);
m = zeros(1, F);
for f = 1:F
    m(f) = T.MeanImportance(T.Feature == "x" + f);
end
end

function R = clf_runs(X, y, g, alg, prior, nrep)
R = zeros(nrep, 2);
for s = 1:nrep
    o = struct('Algorithm', alg, 'Seed', s, 'CVGroups', g, 'Prior', prior, 'ComputeImportance', false);
    sm = ClassificationResult.summarizeFolds(Classifier.classify(X, y, o));
    R(s, :) = [sm.balanced_accuracy, sm.mean_accuracy];
end
end

function R = reg_runs(X, y, g, alg, nrep)
R = zeros(nrep, 1);
for s = 1:nrep
    o = struct('Algorithm', alg, 'Seed', s, 'CVGroups', g, 'ComputeImportance', false);
    sm = RegressionResult.summarizeFolds(Regressor.regress(X, y, o));
    R(s) = sm.R2_pooled;
end
end
