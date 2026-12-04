function S22_rerun_compare(dim, R)
% R1.3 re-run: baseline vs KLSR for CSO/GA/PSO/JADE on CEC2017 (excl F02) at R runs,
% with the bug-fixed operator (opts now pass through; max_evals=2 across hosts).
% Saves incrementally (crash-safe) to results_ablation/raw_RERUN_D<dim>.mat.
    if nargin<1||isempty(dim), dim=50; end
    if nargin<2||isempty(R),   R=30;  end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxFEs=10000*dim; MaxIt=floor(MaxFEs/N);
    kopt=struct('tau',25,'p0',0.30,'p1',0.10,'max_evals',2);
    hosts={'CSO','GA','PSO','JADE'};
    rng(20260127); seeds=randi(2^31-1,R,1);
    outfile=fullfile(outDir,sprintf('raw_RERUN_D%d.mat',dim));

    base=inf(numel(funcs),numel(hosts),R);   % baseline final best
    klsr=inf(numel(funcs),numel(hosts),R);   % KLSR final best
    meta=struct('dim',dim,'N',N,'MaxIt',MaxIt,'R',R,'funcs',funcs,'hosts',{hosts},'seeds',seeds);

    fprintf('=== R1.3 re-run | D=%d N=%d MaxIt=%d R=%d | %d funcs | max_evals=2 ===\n',dim,N,MaxIt,R,numel(funcs));
    for fi=1:numel(funcs)
        F=funcs(fi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim); if isempty(dt)||dt~=dim, dt=dim; end
        for hi=1:numel(hosts)
            bfn=str2func(hosts{hi}); kfn=str2func([hosts{hi} '_KLSR']);
            for r=1:R
                rng(seeds(r),'twister');
                try, b=bfn(N,MaxIt,lb,ub,dt,fobj); if isfinite(b), base(fi,hi,r)=b; end; catch, end
                rng(seeds(r),'twister');
                try, k=kfn(N,MaxIt,lb,ub,dt,fobj,kopt); if isfinite(k), klsr(fi,hi,r)=k; end; catch, end
            end
        end
        % per-function medians line
        fprintf('F%02d ',F);
        for hi=1:numel(hosts)
            bm=median(squeeze(base(fi,hi,:)),'omitnan'); km=median(squeeze(klsr(fi,hi,:)),'omitnan');
            fprintf('%s b=%.2e k=%.2e | ',hosts{hi},bm,km);
        end
        fprintf('\n');
        save(outfile,'base','klsr','meta');   % incremental crash-safe save
    end

    % ---- summary: per-host mean rank (base vs klsr) + Wilcoxon+Holm on per-func medians ----
    fprintf('\n== per-host summary (median over runs, then across funcs) ==\n');
    ps=zeros(1,numel(hosts));
    for hi=1:numel(hosts)
        bmed=median(base(:,hi,:),3,'omitnan'); kmed=median(klsr(:,hi,:),3,'omitnan');
        wins=sum(kmed<bmed); loss=sum(kmed>bmed);
        if exist('signrank','file'), ps(hi)=signrank(kmed,bmed); else, ps(hi)=NaN; end
        fprintf('  %-5s KLSR better on %2d/%d funcs, worse on %2d, signrank p=%.4g\n', hosts{hi}, wins, numel(funcs), loss, ps(hi));
    end
    % Holm across the 4 host-level tests
    [pv,o]=sort(ps); h=nan(1,numel(hosts)); m=numel(hosts);
    for r=1:m, h(o(r))=min(1,pv(r)*(m-r+1)); end
    fprintf('  Holm-adjusted host p: '); for hi=1:numel(hosts), fprintf('%s=%.4g ',hosts{hi},h(hi)); end; fprintf('\n');
    fprintf('Saved: %s\n', outfile);
end
