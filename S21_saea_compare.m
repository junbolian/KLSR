function S21_saea_compare(MaxFEs, R)
% Compare DE-SAEA modes {none, always, gated} under a given (expensive-ish) budget.
    if nargin<1||isempty(MaxFEs), MaxFEs=5000; end
    if nargin<2||isempty(R), R=10; end
    dim=30; N=30; Fs=[1 3 5 7 10 14 16 21 24 30];
    modes={'none','always','gated'}; nM=numel(modes);
    rng(20260927); seeds=randi(2^31-1,R,1);
    best=nan(numel(Fs),nM,R);
    fprintf('=== DE-SAEA compare | D=%d N=%d MaxFEs=%d R=%d ===\n',dim,N,MaxFEs,R);
    fprintf('%-5s %-12s %-12s %-12s\n','F',modes{:});
    for fi=1:numel(Fs)
        F=Fs(fi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim);
        for mi=1:nM
            for r=1:R
                rng(seeds(r),'twister');
                try, b=DE_SAEA(N,MaxFEs,lb,ub,dt,fobj,struct('mode',modes{mi})); if ~isfinite(b), b=Inf; end
                catch, b=Inf; end
                best(fi,mi,r)=b;
            end
        end
        med=squeeze(median(best(fi,:,:),3,'omitnan'));
        fprintf('F%-4d ',F); for mi=1:nM, fprintf('%-12.4e',med(mi)); end; fprintf('\n');
    end
    med_all=median(best,3,'omitnan'); ranks=zeros(size(med_all));
    for f=1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,nM); rr(o)=1:nM; ranks(f,:)=rr; end
    mr=mean(ranks,1);
    fprintf('\n== mean rank (1=best) ==\n'); [sr,so]=sort(mr);
    for j=1:nM, fprintf('  %-8s %.2f\n', modes{so(j)}, sr(j)); end
    id=containers.Map(modes,num2cell(1:nM)); gd=med_all(:,id('gated')); nn=med_all(:,id('none'));
    fprintf('\ngated vs none: gated better on %d/%d funcs, signrank p=%.4g\n', sum(gd<nn), numel(nn), signrank(gd,nn));
end
