function S29_order_boundary(dim, R)
% R1 round-2 points 4(iv) and 13: does the candidate-evaluation ORDER or the
% BOUNDARY-handling strategy change the operator's performance?
%
% Same host (CSO), trigger schedule, per-call budget (E=2) and monotone acceptance;
% arms differ only in candidate ordering and boundary handling:
%   CSO_base        : plain CSO (reference)
%   klsr            : deployed operator, mirror-first, projection (clip) boundary
%   klsr_anchorfirst: anchor-first ordering (same candidate set), projection boundary   [4(iv)]
%   klsr_reflectbnd : deployed operator, mirror-first, REFLECTION boundary               [13]
%   anchor          : opposition reflection only (clip)
%
% Output: results_ablation/raw_ORDBND_D<dim>.mat + printed summary.

    if nargin<1||isempty(dim), dim=50; end
    if nargin<2||isempty(R),   R=30;  end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxIt=floor(10000*dim/N);

    % arm = {name, variant, bound_mode}
    arms = { 'CSO_base','',          '';
             'klsr',            'klsr',    'clip';
             'klsr_anchorfirst','klsr_af', 'clip';
             'klsr_reflectbnd', 'klsr',    'mirror';
             'anchor',          'anchor',  'clip' };
    nM = size(arms,1);
    rng(20260127); seeds=randi(2^31-1,R,1);
    best=nan(numel(funcs),nM,R);

    fprintf('=== R1.2 order/boundary ablation | D=%d R=%d | %d funcs ===\n',dim,R,numel(funcs));
    for fi=1:numel(funcs)
        F=funcs(fi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim); if isempty(dt)||dt~=dim, dt=dim; end
        for mi=1:nM
            for r=1:R
                rng(seeds(r),'twister');
                try
                    if strcmp(arms{mi,1},'CSO_base')
                        b=CSO(N,MaxIt,lb,ub,dt,fobj);
                    else
                        k=struct('tau',50,'p0',0.30,'p1',0.10,'max_evals',2, ...
                                 'variant',arms{mi,2},'bound_mode',arms{mi,3});
                        b=CSO_KLSR(N,MaxIt,lb,ub,dt,fobj,k);
                    end
                    if ~isfinite(b), b=Inf; end
                catch, b=Inf; end
                best(fi,mi,r)=b;
            end
        end
        med=squeeze(median(best(fi,:,:),3,'omitnan'));
        fprintf('F%02d ',F); for mi=1:nM, fprintf('%-11.3e',med(mi)); end; fprintf('\n');
        save(fullfile(outDir,sprintf('raw_ORDBND_D%d.mat',dim)),'best','arms','funcs');
    end

    med_all=median(best,3,'omitnan'); ranks=zeros(size(med_all));
    for f=1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,nM); rr(o)=1:nM; ranks(f,:)=rr; end
    mr=mean(ranks,1);
    fprintf('\n== mean rank (1=best) ==\n'); [sr,so]=sort(mr);
    for j=1:nM, fprintf('  %-18s %.2f\n', arms{so(j),1}, sr(j)); end
    names=arms(:,1);
    idk=find(strcmp(names,'klsr')); ida=find(strcmp(names,'anchor'));
    for mi=1:nM
        v=med_all(:,mi);
        fprintf('  klsr vs %-18s: klsr better %2d/%d, signrank p=%.4g\n', names{mi}, sum(med_all(:,idk)<v), numel(v), signrank(med_all(:,idk),v));
    end
    fprintf('  (anchor arm rank for reference, idx %d)\n', ida);
    fprintf('Saved: %s\n', fullfile(outDir,sprintf('raw_ORDBND_D%d.mat',dim)));
end
