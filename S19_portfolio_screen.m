function S19_portfolio_screen(dim, R)
% Does the adaptive portfolio (AOS over {anchor,de,lintrend}) beat anchor-only?
    if nargin<1||isempty(dim), dim=30; end
    if nargin<2||isempty(R),   R=10;  end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxIt=floor(10000*dim/N);
    methods={'CSO_base','anchor','de','lintrend','portfolio'}; nM=numel(methods);
    rng(20260127); seeds=randi(2^31-1,R,1);
    best=nan(numel(funcs),nM,R);
    fprintf('=== portfolio screen | D=%d R=%d | %d funcs ===\n',dim,R,numel(funcs));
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
    end
    save(fullfile(outDir,sprintf('raw_PORTFOLIO_D%d.mat',dim)),'best','methods','funcs');
    med_all=median(best,3,'omitnan'); ranks=zeros(size(med_all));
    for f=1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,nM); rr(o)=1:nM; ranks(f,:)=rr; end
    mr=mean(ranks,1);
    fprintf('\n== mean rank (1=best) ==\n'); [sr,so]=sort(mr);
    for j=1:nM, fprintf('  %-13s %.2f\n', methods{so(j)}, sr(j)); end
    id=containers.Map(methods,num2cell(1:nM));
    pf=med_all(:,id('portfolio')); an=med_all(:,id('anchor'));
    fprintf('\nportfolio vs anchor: portfolio better on %d/%d funcs, signrank p=%.4g\n', sum(pf<an), numel(an), signrank(pf,an));
end
