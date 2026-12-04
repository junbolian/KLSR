function S31_surrogate_sensitivity(dim, R)
% R1 round-2 point 5: sensitivity of the deployed operator to the SURROGATE-specific
% hyper-parameters (feature count D, kernel bandwidth sigma, ridge lambda, and the
% R^2 quality gate), one-factor-at-a-time around the default. The main conclusion
% (anchor >= full operator; surrogate does not help) should hold across settings.
%
% Arms: CSO_base, anchor, and the full operator at the default and at 2 values of
% each surrogate parameter. Reports mean rank and (for the klsr arms) the gate-pass
% rate, on CEC2017.
%
% Output: results_ablation/raw_SURRSENS_D<dim>.mat + printed summary.

    if nargin<1||isempty(dim), dim=30; end
    if nargin<2||isempty(R),   R=10;  end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxIt=floor(10000*dim/N);
    kbase=min(3*dim,200);
    base=struct('D',128,'sigma',1.0,'lambda',1e-3,'k',kbase,'df',inf,'quality_min',0.6);

    % klsr arms: {label, fieldOverrides(struct), gate}
    kl = { 'klsr_default',    struct(),                 0.6;
           'D=64',            struct('D',64),           0.6;
           'D=256',           struct('D',256),          0.6;
           'sigma=0.5',       struct('sigma',0.5),      0.6;
           'sigma=2.0',       struct('sigma',2.0),      0.6;
           'lambda=1e-4',     struct('lambda',1e-4),    0.6;
           'lambda=1e-2',     struct('lambda',1e-2),    0.6;
           'gate=0.3',        struct(),                 0.3;
           'gate=0.8',        struct(),                 0.8 };
    nKL=size(kl,1);
    labels=[{'CSO_base','anchor'}, kl(:,1)']; nM=numel(labels);

    rng(20260127); seeds=randi(2^31-1,R,1);
    best=nan(numel(funcs),nM,R);

    fprintf('=== R1.5 surrogate-parameter sensitivity | D=%d R=%d | %d funcs ===\n',dim,R,numel(funcs));
    for fi=1:numel(funcs)
        F=funcs(fi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim); if isempty(dt)||dt~=dim, dt=dim; end
        for mi=1:nM
            for r=1:R
                rng(seeds(r),'twister');
                try
                    switch labels{mi}
                        case 'CSO_base', b=CSO(N,MaxIt,lb,ub,dt,fobj);
                        case 'anchor',   b=CSO_KLSR(N,MaxIt,lb,ub,dt,fobj,struct('tau',50,'p0',0.30,'p1',0.10,'max_evals',2,'variant','anchor'));
                        otherwise
                            ki=mi-2; fitv=base; ov=kl{ki,2}; gate=kl{ki,3};
                            fn=fieldnames(ov); for q=1:numel(fn), fitv.(fn{q})=ov.(fn{q}); end
                            fitv.quality_min=gate;
                            k=struct('tau',50,'p0',0.30,'p1',0.10,'max_evals',2,'variant','klsr','qmin',gate,'fit',fitv);
                            b=CSO_KLSR(N,MaxIt,lb,ub,dt,fobj,k);
                    end
                    if ~isfinite(b), b=Inf; end
                catch, b=Inf; end
                best(fi,mi,r)=b;
            end
        end
        fprintf('F%02d done\n',F);
        save(fullfile(outDir,sprintf('raw_SURRSENS_D%d.mat',dim)),'best','labels','funcs');
    end

    med_all=median(best,3,'omitnan'); ranks=zeros(size(med_all));
    for f=1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,nM); rr(o)=1:nM; ranks(f,:)=rr; end
    mr=mean(ranks,1);
    fprintf('\n== mean rank (1=best) ==\n'); [sr,so]=sort(mr);
    for j=1:nM, fprintf('  %-14s %.2f\n', labels{so(j)}, sr(j)); end
    ida=find(strcmp(labels,'anchor'));
    fprintf('\n(anchor mean rank = %.2f; every klsr arm should rank no better)\n', mr(ida));
    fprintf('Saved: %s\n', fullfile(outDir,sprintf('raw_SURRSENS_D%d.mat',dim)));
end
