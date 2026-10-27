function make_stratified_reference(outfile)
% Reference for the E/I stratified features (computeCellTypeGraphFeatures,
% computeCellTypeCorrelationFeatures and the balance / activity summaries of
% RecordingProcessor.computeCellTypeFeatures) on small fixed inputs.
% Run: matlab -batch "run('<DeePhys>/startup.m'); make_stratified_reference('stratified_reference.mat')"
if nargin < 1, outfile = 'stratified_reference.mat'; end
rng(11);
N = 16;
bd = double(rand(N) < 0.35); bd(1:N+1:end) = 0;
bu = triu(rand(N) < 0.4, 1); bu = double(bu | bu');
wu = rand(N); wu = (wu + wu') / 2; wu(1:N+1:end) = 0; wu(3, 5) = NaN; wu(5, 3) = NaN;
fr = 0.2 + 5 * rand(N, 1); fr(4) = NaN;
cv2 = rand(N, 1); fano = 1 + rand(N, 1); lvr = rand(N, 1); lvr(2) = NaN;   % ISIBimodality absent

cases = struct('name', {}, 'labels', {});
cases(1).name = 'mixed';     cases(1).labels = [1 1 2 1 1 2 1 NaN 2 1 1 2 1 2 1 NaN];
cases(2).name = 'few_inh';   cases(2).labels = [1 1 2 1 1 1 1 NaN 2 1 1 1 1 1 1 NaN];
cases(3).name = 'no_inh';    cases(3).labels = [1 1 1 1 1 1 1 NaN 1 1 1 1 1 1 1 NaN];

R = struct('N', N, 'bd', bd, 'bu', bu, 'wu', wu, 'fr', fr, 'cv2', cv2, 'fano', fano, 'lvr', lvr);
R.names = {cases.name};
for c = 1:numel(cases)
    labels = cases(c).labels;
    conn = struct();
    conn.CCG.bd = bd;
    conn.STTC.bu = bu;
    [nw, un] = computeCellTypeGraphFeatures(conn, labels, struct('SmallWorldnessIterations', 10));
    s = struct();
    s.graph_names = nw.Properties.VariableNames;
    s.graph_values = nw{1, :};
    s.graph_unit_names = un.Properties.VariableNames;
    s.graph_unit = un{:, :};
    [cn, cu] = computeCellTypeCorrelationFeatures(wu, labels);
    s.corr_names = cn.Properties.VariableNames;
    s.corr_values = cn{1, :};
    s.corr_unit = cu{:, :};
    % balance and activity: expressions of RecordingProcessor.computeCellTypeFeatures
    exc_mask = labels == 1; inh_mask = labels == 2;
    n_exc = sum(exc_mask); n_inh = sum(inh_mask);
    b = [n_exc / max(n_exc + n_inh, 1), mean(fr(exc_mask), 'omitnan'), mean(fr(inh_mask), 'omitnan')];
    b(4) = b(2) / max(b(3), eps);
    s.balance = b;
    a = [];
    for v = {cv2, fano, lvr, NaN(N, 1)}
        a = [a, mean(v{1}(exc_mask), 'omitnan'), mean(v{1}(inh_mask), 'omitnan')]; %#ok<AGROW>
    end
    s.activity = a;
    R.(cases(c).name) = s;
end
save(outfile, '-struct', 'R', '-v7');
end
