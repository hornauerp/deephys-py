addpath(genpath('E:\Git\DeePhys\Classes')); addpath(genpath('E:\Git\DeePhys\Functions'));
out = fullfile(pwd, 'leiden_ref.h5'); if exist(out,'file'), delete(out); end
rng(1,'twister');
% planted partition graph
sizes = [60 60 60 60]; lab = repelem(1:4, sizes)'; n = numel(lab);
P = double(lab == lab') * 0.3 + double(lab ~= lab') * 0.02;
U = triu(rand(n) < P, 1); A = sparse(double(U | U'));
[i,j,w] = find(A);
wr(out,'/planted/i',i-1); wr(out,'/planted/j',j-1); wr(out,'/planted/w',w); wr(out,'/planted/n',n); wr(out,'/planted/truth',lab-1);
% kNN graph of overlapping clusters
X = [randn(100,6); randn(100,6)+1.5; randn(100,6)+[0 0 0 3 3 3]];
W = CellTypeClassifier.knnGraph(X, 15);
[i,j,w] = find(W);
wr(out,'/knn/i',i-1); wr(out,'/knn/j',j-1); wr(out,'/knn/w',w); wr(out,'/knn/n',size(W,1));
% Leiden restarts (DeePhys implementation)
for g = ["planted","knn"]
    if g=="planted", G = A; else, G = W; end
    qs = zeros(1,20); parts = zeros(size(G,1),20);
    for r = 1:20
        rng(100+r,'twister'); [M,Q] = leidenCommunities(G,1); qs(r)=Q; parts(:,r)=M-1;
    end
    wr(out,"/"+g+"/Q",qs); wr(out,"/"+g+"/parts",parts);
end
% seed selection on the planted graph
resp = false(n,1); c0 = find(lab==1); resp(c0(randperm(60,30))) = true;
oth = find(lab~=1); resp(oth(randperm(numel(oth),2))) = true;
pc = struct('LouvainResolution',1,'LouvainRestarts',10,'SeedFDR',0.05,'StratifyEnrichment',false,'Algorithm',"leiden");
[inh, exc] = CellTypeClassifier.enrichmentSeeds(A, resp, true(n,1), pc, 3);
wr(out,'/seeds/resp',double(resp)); wr(out,'/seeds/inh',inh-1); wr(out,'/seeds/exc',exc-1);
% WNN
Xw = [randn(60,12); randn(60,12)+2]; is_acg = [true(1,6) false(1,6)];
[Ww, info] = CellTypeClassifier.wnnGraph(Xw, is_acg, 8);
[i,j,w] = find(Ww);
wr(out,'/wnn/X',Xw); wr(out,'/wnn/is_acg',double(is_acg)); wr(out,'/wnn/i',i-1); wr(out,'/wnn/j',j-1); wr(out,'/wnn/w',w); wr(out,'/wnn/weights',info.weights);
function wr(f,name,v)
    v = double(v); if isscalar(v), v = [v 0]; v = v(1); end
    h5create(f,char(name),max(size(v),1)); h5write(f,char(name),v);
end
