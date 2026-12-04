function S30_stagnation_broad(dim, R)
% R1 round-2 point 7: broaden the stagnation-alleviation comparison. Same host,
% budget and trigger; only the injected remedy differs:
%   CSO_base      : plain host (reference)
%   anchor        : stall-triggered opposition reflection about p/g (the proposal)
%   restart       : uniform random immigrant
%   restart_gauss : informed reinitialization (Gaussian immigrant around the global best)
%   diversity     : reflection across the population centroid (diversity-preserving)
%   quasi_oppo    : quasi-opposition-based learning (Rahnamayan et al.)
%
% Output: results_ablation/raw_STAGNBROAD_D<dim>.mat + printed summary (mean ranks +
% Holm-corrected pairwise signed-rank of anchor against each remedy).

    if nargin<1||isempty(dim), dim=50; end
    if nargin<2||isempty(R),   R=30;  end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxIt=floor(10000*dim/N);
    methods={'CSO_base','anchor','restart','restart_gauss','diversity','quasi_oppo'}; nM=numel(methods);
    rng(20260127); seeds=randi(2^31-1,R,1);
    best=nan(numel(funcs),nM,R);

    fprintf('=== R1.7 broad stagnation comparison | D=%d R=%d | %d funcs ===\n',dim,R,numel(funcs));
    for fi=1:numel(funcs)
        F=funcs(fi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim); if isempty(dt)||dt~=dim, dt=dim; end
        for mi=1:nM
            for r=1:R
                rng(seeds(r),'twister');
                try
                    if strcmp(methods{mi},'CSO_base'), b=CSO(N,MaxIt,lb,ub,dt,fobj);
                    else, b=CSO_MECH(N,MaxIt,lb,ub,dt,fobj,struct('mech',methods{mi})); end
                    if ~isfinite(b), b=Inf; end
                catch, b=Inf; end
                best(fi,mi,r)=b;
            end
        end
        med=squeeze(median(best(fi,:,:),3,'omitnan'));
        fprintf('F%02d ',F); for mi=1:nM, fprintf('%-11.3e',med(mi)); end; fprintf('\n');
        save(fullfile(outDir,sprintf('raw_STAGNBROAD_D%d.mat',dim)),'best','methods','funcs');
    end

    med_all=median(best,3,'omitnan'); ranks=zeros(size(med_all));
    for f=1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,nM); rr(o)=1:nM; ranks(f,:)=rr; end
    mr=mean(ranks,1);
    fprintf('\n== mean rank (1=best) ==\n'); [sr,so]=sort(mr);
    for j=1:nM, fprintf('  %-14s %.2f\n', methods{so(j)}, sr(j)); end
    ida=find(strcmp(methods,'anchor')); an=med_all(:,ida);
    others=setdiff(1:nM,ida); praw=zeros(1,numel(others));
    for j=1:numel(others), praw(j)=signrank(an,med_all(:,others(j))); end
    [sp,ix]=sort(praw); m=numel(sp); adj=zeros(1,m); run=0;
    for i=1:m, run=max(run,(m-i+1)*sp(i)); adj(i)=min(run,1); end
    holm=zeros(1,m); holm(ix)=adj;
    fprintf('\n== anchor vs each remedy (Holm-corrected) ==\n');
    for j=1:numel(others)
        v=med_all(:,others(j));
        fprintf('  anchor vs %-14s: better %2d/%d, raw p=%.4g, holm p=%.4g %s\n', ...
            methods{others(j)}, sum(an<v), numel(an), praw(j), holm(j), tern(holm(j)<0.05,'*',''));
    end
    fprintf('Saved: %s\n', fullfile(outDir,sprintf('raw_STAGNBROAD_D%d.mat',dim)));
end
function o=tern(c,a,b), if c, o=a; else, o=b; end, end
