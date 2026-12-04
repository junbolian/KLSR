function S30_resume(dim, R)
% Resume S30_stagnation_broad (R1 round-2 point 7). The original run was killed
% at F20/29 when the previous session ended (process terminate, not a code error).
% This loads the partial raw_STAGNBROAD_D<dim>.mat, computes ONLY the functions
% whose runs are not all finite yet (same seeds, same dispatch), re-saves, and
% prints the same final summary (mean ranks + Holm-corrected signed-rank of anchor
% vs each remedy). Seeds are regenerated identically via rng(20260127).

    if nargin<1||isempty(dim), dim=50; end
    if nargin<2||isempty(R),   R=30;  end
    outDir=fullfile(pwd,'results_ablation');
    matf=fullfile(outDir,sprintf('raw_STAGNBROAD_D%d.mat',dim));
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxIt=floor(10000*dim/N);
    methods={'CSO_base','anchor','restart','restart_gauss','diversity','quasi_oppo'}; nM=numel(methods);
    rng(20260127); seeds=randi(2^31-1,R,1);

    if exist(matf,'file')
        S=load(matf); best=S.best;
        assert(isequal(S.methods,methods),'method list mismatch');
        assert(isequal(S.funcs,funcs),'funcs vector mismatch');
    else
        best=nan(numel(funcs),nM,R);
    end

    done=false(1,numel(funcs));
    for i=1:numel(funcs), done(i)=all(isfinite(reshape(best(i,:,:),1,[]))); end
    todo=find(~done);
    fprintf('=== R1.7 RESUME | D=%d R=%d | %d funcs already done, %d to run ===\n', ...
            dim,R,sum(done),numel(todo));
    fprintf('resuming func-indices: %s\n', mat2str(todo));

    for fi=todo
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
        save(matf,'best','methods','funcs');
    end

    % ---- final summary (identical to S30_stagnation_broad) ----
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
    fprintf('Saved: %s\n', matf);
end
function o=tern(c,a,b), if c, o=a; else, o=b; end, end
