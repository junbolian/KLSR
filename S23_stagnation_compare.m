function S23_stagnation_compare(dim, R)
% R3.5: compare the stall-triggered opposition reflection (anchor) against generic
% stagnation-alleviation mechanisms under an identical host, budget, and trigger:
% population restart (random immigrant) and diversity-preserving (centroid reflection),
% plus the plain host. Are the operator's gains different from simply restarting or
% maintaining diversity, and is it competitive?
    if nargin<1||isempty(dim), dim=30; end
    if nargin<2||isempty(R),   R=30;  end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxIt=floor(10000*dim/N);
    methods={'CSO_base','anchor','restart','diversity'}; nM=numel(methods);
    rng(20260127); seeds=randi(2^31-1,R,1);
    best=nan(numel(funcs),nM,R);
    fprintf('=== R3.5 stagnation-alleviation comparison | D=%d R=%d | %d funcs ===\n',dim,R,numel(funcs));
    for fi=1:numel(funcs)
        F=funcs(fi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim);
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
        save(fullfile(outDir,sprintf('raw_STAGN_D%d.mat',dim)),'best','methods','funcs');
    end
    med_all=median(best,3,'omitnan'); ranks=zeros(size(med_all));
    for f=1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,nM); rr(o)=1:nM; ranks(f,:)=rr; end
    mr=mean(ranks,1);
    fprintf('\n== mean rank (1=best) ==\n'); [sr,so]=sort(mr);
    for j=1:nM, fprintf('  %-10s %.2f\n', methods{so(j)}, sr(j)); end
    id=containers.Map(methods,num2cell(1:nM)); an=med_all(:,id('anchor'));
    for mi=1:nM
        if strcmp(methods{mi},'anchor'), continue; end
        v=med_all(:,mi);
        fprintf('  anchor vs %-10s : anchor better on %2d/%d, signrank p=%.4g\n', methods{mi}, sum(an<v), numel(an), signrank(an,v));
    end
    fprintf('Saved: %s\n', fullfile(outDir,sprintf('raw_STAGN_D%d.mat',dim)));
end
