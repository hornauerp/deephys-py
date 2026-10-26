% Generates the statistics reference for deephys-py (inputs and MATLAB outputs).
rng(20261026);
out = struct();
tails = {'both','right','left'};
methods = {'','exact','approximate'};

%% ---- ranksum ----
specs = {[2 3],[3 3],[1 5],[4 5],[5 4],[4 6],[5 7],[6 6],[9 9],[9 10],[10 10],[3 15],[8 25],[15 40],[30 30],[1 30],[7 12],[12 7]};
kinds = {'cont','int','intzero'};
RS = {};
for s = 1:numel(specs)
  for k = 1:numel(kinds)
    n = specs{s};
    switch kinds{k}
      case 'cont', x = randn(n(1),1); y = randn(n(2),1) + 0.5;
      case 'int',  x = randi(4,n(1),1); y = randi(5,n(2),1);
      case 'intzero', x = randi([0 2],n(1),1); y = randi([0 1],n(2),1);
    end
    RS{end+1} = struct('x',x,'y',y); %#ok<SAGROW>
  end
end
RS{end+1} = struct('x',[1;2;NaN;4;5;6],'y',[3;NaN;7;8;9]);
RS{end+1} = struct('x',ones(5,1),'y',ones(7,1));
RS{end+1} = struct('x',ones(12,1),'y',ones(13,1));
rows = [];
for c = 1:numel(RS)
  x = RS{c}.x; y = RS{c}.y;
  for m = 1:3
    for t = 1:3
      if m==2 && min(numel(x),numel(y)) > 16, continue; end
      if t>1 && m==1 && mod(c,3)~=0, continue; end
      args = {'tail',tails{t}};
      if m>1, args = [args, {'method',methods{m}}]; end %#ok<AGROW>
      warning('off','all');
      [p,~,st] = ranksum(x,y,args{:});
      warning('on','all');
      z = st.zval; if isempty(z), z = NaN; end
      rows(end+1,:) = [c m t p st.ranksum z]; %#ok<AGROW>
    end
  end
end
out.rs_x = cellfun(@(s) s.x, RS, 'UniformOutput', false);
out.rs_y = cellfun(@(s) s.y, RS, 'UniformOutput', false);
out.rs_rows = rows;

%% ---- signrank ----
ns = [1 3 5 8 12 15 16 20 40];
SR = {};
for i = 1:numel(ns)
  n = ns(i);
  x = randn(n,1); y = x + randn(n,1)*0.5 + 0.3;  SR{end+1} = struct('x',x,'y',y); %#ok<SAGROW>
  xi = randi(6,n,1); yi = randi(6,n,1);          SR{end+1} = struct('x',xi,'y',yi); %#ok<SAGROW>
  x0 = randn(n,1); SR{end+1} = struct('x',x0,'y',[]); %#ok<SAGROW>
end
SR{end+1} = struct('x',[1;2;3;4;5],'y',[1;2;3;4;5]);
SR{end+1} = struct('x',[1;2;NaN;4;5;7;9],'y',[2;2;3;NaN;7;1;0]);
SR{end+1} = struct('x',[0.2;0.3;0.4;0.5],'y',[0.2;0.3;0.4;0.5]+[0.3;1e-17;0.3;0.2]);
rows = [];
for c = 1:numel(SR)
  x = SR{c}.x; y = SR{c}.y;
  for m = 1:3
    for t = 1:3
      if m==2 && numel(x) > 20, continue; end
      if t>1 && m==1 && mod(c,2)~=0, continue; end
      args = {'tail',tails{t}};
      if m>1, args = [args, {'method',methods{m}}]; end %#ok<AGROW>
      if isempty(y), [p,~,st] = signrank(x,[],args{:}); else, [p,~,st] = signrank(x,y,args{:}); end
      z = st.zval; if isempty(z), z = NaN; end
      rows(end+1,:) = [c m t p st.signedrank z]; %#ok<AGROW>
    end
  end
end
out.sr_x = cellfun(@(s) s.x, SR, 'UniformOutput', false);
out.sr_y = cellfun(@(s) s.y, SR, 'UniformOutput', false);
out.sr_rows = rows;

%% ---- ttest2 / ttest ----
T2 = {};
for s = [2 3 5 10 40]
  T2{end+1} = struct('x',randn(s,1),'y',randn(s+3,1)*2+0.4); %#ok<SAGROW>
end
T2{end+1} = struct('x',[1;2;NaN;4;5],'y',[3;4;5;NaN;9;1]);
T2{end+1} = struct('x',ones(4,1)*3,'y',ones(5,1)*3);
T2{end+1} = struct('x',ones(4,1)*3,'y',ones(5,1)*4);
T2{end+1} = struct('x',[1;1;1],'y',[2;3]);
rows = [];
vts = {'equal','unequal'};
for c = 1:numel(T2)
  for v = 1:2
    for t = 1:3
      warning('off','all');
      [~,p,ci,st] = ttest2(T2{c}.x,T2{c}.y,'vartype',vts{v},'tail',tails{t});
      warning('on','all');
      rows(end+1,:) = [c v t p st.tstat st.df ci(1) ci(2)]; %#ok<AGROW>
    end
  end
end
out.t2_x = cellfun(@(s) s.x, T2, 'UniformOutput', false);
out.t2_y = cellfun(@(s) s.y, T2, 'UniformOutput', false);
out.t2_rows = rows;
rows = [];
for c = 1:numel(SR)
  x = SR{c}.x; y = SR{c}.y; if isempty(y), continue; end
  if sum(~isnan(x-y)) < 2, continue; end
  warning('off','all'); [~,p,~,st] = ttest(x,y); warning('on','all');
  rows(end+1,:) = [c p st.tstat st.df]; %#ok<AGROW>
end
out.tp_rows = rows;

%% ---- anova1 / kruskalwallis ----
KW = {};
sizes = {[5 6],[3 4 5],[8 8 8],[2 2 2 2],[10 12 9 11 7],[1 5 5],[6 6]};
for i = 1:numel(sizes)
  sz = sizes{i}; v = []; g = [];
  for j = 1:numel(sz)
    v = [v; randn(sz(j),1) + 0.3*j]; g = [g; j*ones(sz(j),1)]; %#ok<AGROW>
  end
  KW{end+1} = struct('v',v,'g',g); %#ok<SAGROW>
  vi = randi(5,sum(sz),1);  KW{end+1} = struct('v',vi,'g',g); %#ok<SAGROW>
end
KW{end+1} = struct('v',[1;2;NaN;4;5;6;7;8],'g',[1;1;1;2;2;2;3;3]);
rows = [];
for c = 1:numel(KW)
  [p1,tb1] = kruskalwallis(KW{c}.v,KW{c}.g,'off');
  [p2,tb2] = anova1(KW{c}.v,KW{c}.g,'off');
  rows(end+1,:) = [c p1 tb1{2,5} p2 tb2{2,5} tb2{3,3}]; %#ok<AGROW>
end
out.kw_v = cellfun(@(s) s.v, KW, 'UniformOutput', false);
out.kw_g = cellfun(@(s) s.g, KW, 'UniformOutput', false);
out.kw_rows = rows;

%% ---- lillietest ----
LL = {};
for n = [4 5 6 7 8 9 12 15 20 21 30 60 200]
  LL{end+1} = randn(n,1); %#ok<SAGROW>
  LL{end+1} = exp(randn(n,1)); %#ok<SAGROW>
  LL{end+1} = randi(4,n,1) + 0.0; %#ok<SAGROW>
end
rows = [];
for c = 1:numel(LL)
  warning('off','all');
  [h,p,ks,cv] = lillietest(LL{c});
  warning('on','all');
  rows(end+1,:) = [c h p ks cv]; %#ok<AGROW>
end
out.ll_x = LL;
out.ll_rows = rows;

%% ---- corrections ----
CP = {[0.01 0.04 0.03 0.005], [0.5], [NaN NaN], [0.2 NaN 0.01 0.03 NaN 0.5 0.5], [0 1 0.5 0.5 0.5], rand(1,25).^2, [0.04 0.04 0.04], [1e-10 0.2 NaN 1]};
fdr = {}; holm = {};
for c = 1:numel(CP)
  fdr{c} = StatisticalTest.fdrCorrection(CP{c}(:))'; %#ok<SAGROW>
  holm{c} = StatisticalTest.holmCorrection(CP{c}(:))'; %#ok<SAGROW>
end
out.cp_p = CP; out.cp_fdr = fdr; out.cp_holm = holm;

%% ---- compareGroups / anova / pairedComparison ----
CG = {};
CG{end+1} = struct('v',[randn(15,1); randn(20,1)+1.2], 'g',[ones(15,1); 2*ones(20,1)], 'cl',[], 'test','auto');
CG{end+1} = struct('v',[exp(randn(15,1)*1.5); exp(randn(20,1)*1.5)+1], 'g',[ones(15,1); 2*ones(20,1)], 'cl',[], 'test','auto');
CG{end+1} = struct('v',[randn(5,1); randn(6,1)+1], 'g',[ones(5,1); 2*ones(6,1)], 'cl',[], 'test','auto');
CG{end+1} = struct('v',[randn(15,1); randn(20,1)+1.2], 'g',[ones(15,1); 2*ones(20,1)], 'cl',[], 'test','ranksum');
CG{end+1} = struct('v',[randn(15,1); randn(20,1)+1.2], 'g',[ones(15,1); 2*ones(20,1)], 'cl',[], 'test','ttest');
v = [randn(60,1); randn(80,1)+0.8]; g = [ones(60,1); 2*ones(80,1)];
cl = [repelem((1:4)',15); repelem((5:9)',16)];
CG{end+1} = struct('v',v,'g',g,'cl',cl,'test','ranksum');
CG{end+1} = struct('v',v,'g',g,'cl',cl,'test','ttest');
v(3) = NaN; v(70) = NaN;
CG{end+1} = struct('v',v,'g',g,'cl',[],'test','auto');
CG{end+1} = struct('v',ones(10,1)*2,'g',[ones(5,1);2*ones(5,1)],'cl',[],'test','ranksum');
cgrows = zeros(numel(CG),10); cgnames = cell(numel(CG),1);
for c = 1:numel(CG)
  s = CG{c};
  if isempty(s.cl), r = StatisticalTest.compareGroups(s.v,s.g,'test',s.test);
  else, r = StatisticalTest.compareGroups(s.v,s.g,'test',s.test,'Clusters',s.cl); end
  st = r.stat; if isempty(st), st = NaN; end
  cgrows(c,:) = [r.p st r.effect_size r.group_means r.group_medians r.group_ns r.significant];
  cgnames{c} = char(r.test_name);
end
out.cg_v = cellfun(@(s) s.v, CG, 'UniformOutput', false);
out.cg_g = cellfun(@(s) s.g, CG, 'UniformOutput', false);
out.cg_cl = cellfun(@(s) s.cl, CG, 'UniformOutput', false);
out.cg_test = cellfun(@(s) s.test, CG, 'UniformOutput', false);
out.cg_rows = cgrows; out.cg_names = cgnames;

AN = {};
sz = [12 14 10 9];
v = []; g = [];
for j = 1:4, v = [v; randn(sz(j),1) + 0.4*j]; g = [g; j*ones(sz(j),1)]; end %#ok<AGROW>
AN{end+1} = struct('v',v,'g',g,'test','auto');
AN{end+1} = struct('v',exp(v),'g',g,'test','auto');
AN{end+1} = struct('v',v,'g',g,'test','kruskalwallis');
AN{end+1} = struct('v',v(1:30),'g',g(1:30),'test','anova');
AN{end+1} = struct('v',[randi(3,20,1); randi(4,20,1); randi(3,20,1)],'g',[ones(20,1);2*ones(20,1);3*ones(20,1)],'test','auto');
corrs = {'bonferroni','holm','fdr','none'};
anrows = []; ph = {};
for c = 1:numel(AN)
  for k = 1:4
    r = StatisticalTest.anova(AN{c}.v,AN{c}.g,'test',AN{c}.test,'correction',corrs{k});
    anrows(end+1,:) = [c k r.p_omnibus r.stat strcmp(r.test_name,"anova")]; %#ok<AGROW>
    ph{end+1} = [r.posthoc.p_raw r.posthoc.p_corrected]; %#ok<AGROW>
  end
end
out.an_v = cellfun(@(s) s.v, AN, 'UniformOutput', false);
out.an_g = cellfun(@(s) s.g, AN, 'UniformOutput', false);
out.an_test = cellfun(@(s) s.test, AN, 'UniformOutput', false);
out.an_rows = anrows; out.an_ph = ph;

PC = {};
n = 14; a = randn(n,1); PC{end+1} = struct('pre',a,'post',a+0.4+0.5*randn(n,1),'ids',[],'test','auto');
a = exp(randn(n,1)); PC{end+1} = struct('pre',a,'post',a.*exp(0.8+randn(n,1)),'ids',[],'test','auto');
a = randn(6,1); PC{end+1} = struct('pre',a,'post',a+0.5+randn(6,1)*0.3,'ids',[],'test','auto');
a = randn(10,1); b = a+1+0.5*randn(10,1); b(4) = NaN;  PC{end+1} = struct('pre',a,'post',b,'ids',(1:10)','test','auto');
a = randn(9,1); PC{end+1} = struct('pre',a,'post',a+0.5+randn(9,1)*0.3,'ids',[],'test','signrank');
a = randn(9,1); PC{end+1} = struct('pre',a,'post',a+0.5+randn(9,1)*0.3,'ids',[],'test','ttest');
pcrows = zeros(numel(PC),7); pcn = cell(numel(PC),1);
for c = 1:numel(PC)
  s = PC{c};
  r = StatisticalTest.pairedComparison(s.pre,s.post,s.ids,'test',s.test);
  st = r.stat; if isempty(st), st = NaN; end
  pcrows(c,:) = [r.p st r.effect_size r.mean_diff r.median_diff r.n_pairs r.significant];
  pcn{c} = char(r.test_name);
end
out.pc_pre = cellfun(@(s) s.pre, PC, 'UniformOutput', false);
out.pc_post = cellfun(@(s) s.post, PC, 'UniformOutput', false);
out.pc_ids = cellfun(@(s) s.ids, PC, 'UniformOutput', false);
out.pc_test = cellfun(@(s) s.test, PC, 'UniformOutput', false);
out.pc_rows = pcrows; out.pc_names = pcn;

%% ---- mixed models ----
MM = {};
D = struct('name','balanced_3v3','formula','y ~ Mutation + (1|Culture)');
D.T = mkTable(3,3,repmat(20,1,6),0,false,1.0,false); MM{end+1} = D;
D = struct('name','boundary_3v3','formula','y ~ Mutation + (1|Culture)');
D.T = mkTable(3,3,repmat(20,1,6),0,false,-1,false); MM{end+1} = D;
D = struct('name','boundary_unbalanced_5','formula','y ~ Mutation + (1|Culture)');
D.T = mkTable(2,3,[7 30 12 5 22],0,false,-1,false); MM{end+1} = D;
D = struct('name','boundary_slope','formula','y ~ DIV + (DIV|Culture)');
D.T = mkTable(3,3,repmat(5,1,6),4,false,0,false); MM{end+1} = D;
D = struct('name','unbalanced_4v4','formula','y ~ Mutation + (1|Culture)');
D.T = mkTable(4,4,[5 12 40 25 8 15 30 6],0,false,0.6,false); MM{end+1} = D;
D = struct('name','longitudinal_8','formula','y ~ DIV*Mutation + (1|Culture)');
D.T = mkTable(4,4,repmat(3,1,8),4,false,0.6,false); MM{end+1} = D;
D = struct('name','longitudinal_8_unbalanced','formula','y ~ DIV*Mutation + (1|Culture)');
D.T = mkTable(4,4,repmat(3,1,8),4,true,1.0,false); MM{end+1} = D;
D = struct('name','threelevel_7','formula','y ~ Treatment + Cov + (1|Culture)');
D.T = mkTable3(7); MM{end+1} = D;
D = struct('name','randslope_8','formula','y ~ DIV*Mutation + (DIV|Culture)');
D.T = mkTable(4,4,repmat(4,1,8),5,true,0.6,true); MM{end+1} = D;
D = struct('name','crossed','formula','y ~ Mutation + (1|Culture) + (1|Batch)');
D.T = mkTableCrossed(); MM{end+1} = D;
D = struct('name','smallculture_5','formula','y ~ Mutation + (1|Culture)');
D.T = mkTable(2,3,[9 14 7 20 11],0,false,0.9,false); MM{end+1} = D;

mmout = cell(1,numel(MM));
for c = 1:numel(MM)
  D = MM{c};
  r = StatisticalTest.mixedEffects(D.T, D.formula);
  [beta, bnames, fst] = fixedEffects(r.lme, 'DFMethod','satterthwaite');
  o = struct();
  o.name = D.name; o.formula = D.formula;
  o.names = cellstr(bnames.Name); o.beta = beta;
  o.coef = [fst.Estimate fst.SE fst.tStat fst.DF fst.pValue fst.Lower fst.Upper];
  at = r.anova_table;
  o.terms = cellstr(at.Term); o.anova = [at.FStat at.DF1 at.DF2 at.pValue];
  [psi, mse] = covarianceParameters(r.lme);
  o.psi = psi; o.mse = mse;
  o.r2 = [r.R2_marginal r.R2_conditional];
  o.loglik = r.lme.LogLikelihood;
  tt = D.T; vars = tt.Properties.VariableNames;
  for k = 1:numel(vars)
    col = tt.(vars{k});
    if iscategorical(col), col = cellstr(col); end
    o.data.(vars{k}) = col;
  end
  mmout{c} = o;
end
out.mm = mmout;
out.matlab_version = version;
save('stats_reference.mat','-struct','out','-v7');
disp('done');

function T = mkTable(nA,nB,nunits,ndiv,unbal,culsd,slope)
  ncul = nA+nB;
  y = []; mut = {}; cul = {}; div = [];
  nd = max(ndiv,1);
  for c = 1:ncul
    isB = c > nA;
    ce = max(culsd,0)*randn; cs = 0.3*randn*slope;
    for d = 1:nd
      divv = (d-1)*(ndiv>0);
      for u = 1:nunits(c)
        if unbal && rand < 0.25, continue; end
        mu = 1 + 0.8*isB + ce + (ndiv>0)*(0.5 + 0.4*isB + cs)*divv/2;
        y(end+1,1) = mu + randn; %#ok<AGROW>
        mut{end+1,1} = char('A'+isB); %#ok<AGROW>
        cul{end+1,1} = sprintf('C%d',c); %#ok<AGROW>
        div(end+1,1) = divv; %#ok<AGROW>
      end
    end
  end
  if culsd < 0
    cc = categorical(cul); for lv = categories(cc)', m = cc==lv{1}; y(m) = y(m) - mean(y(m)) + 1 + 0.8*strcmp(mut{find(m,1)},'B'); end
  end
  if ndiv > 0
    T = table(y,div,categorical(mut),categorical(cul),'VariableNames',{'y','DIV','Mutation','Culture'});
  else
    T = table(y,categorical(mut),categorical(cul),'VariableNames',{'y','Mutation','Culture'});
  end
end
function T = mkTable3(ncul)
  y=[];tr={};cul={};cov=[];
  for c = 1:ncul
    t = mod(c-1,3); ce = 1.3*randn;
    for u = 1:(6+3*c)
      cv = randn;
      y(end+1,1) = 2 + 0.9*(t==1) - 0.5*(t==2) + 0.6*cv + ce + randn; %#ok<AGROW>
      tr{end+1,1} = char('A'+t); cul{end+1,1} = sprintf('C%d',c); cov(end+1,1) = cv; %#ok<AGROW>
    end
  end
  T = table(y,categorical(tr),cov,categorical(cul),'VariableNames',{'y','Treatment','Cov','Culture'});
end
function T = mkTableCrossed()
  y=[];mut={};cul={};bat={};
  eb = randn(3,1)*0.5;
  for c = 1:8
    isB = c>4; ce = 0.6*randn; b = mod(c-1,3)+1;
    for u = 1:(5+2*c)
      y(end+1,1) = 1 + 0.8*isB + ce + eb(b) + randn; %#ok<AGROW>
      mut{end+1,1} = char('A'+isB); cul{end+1,1} = sprintf('C%d',c); bat{end+1,1} = sprintf('B%d',b); %#ok<AGROW>
    end
  end
  T = table(y,categorical(mut),categorical(cul),categorical(bat),'VariableNames',{'y','Mutation','Culture','Batch'});
end
