function S17_sampling_sweep()
% Decisive test of the "optimized sampling" idea for the surrogate direction.
% (1) sigma x M grid with trust-region local sampling: can any tuning lift
%     |cos(true, surrogate)| above the random baseline on CEC2017?
% (2) stratify cos by true-gradient magnitude |gTrue|: is the direction only
%     recoverable where the gradient is large (i.e., NOT at stalled points)?
    global KLSR_GRADLOG; %#ok<GVMIS>
    dim=30; N=100; MaxIt=floor(10000*dim/N);
    Fs=[5 10 14 21]; seeds=[1001 1002];
    sigmas=[0.5 1.0 2.0]; Ms=[60 200];
    randbase = sqrt(2/(pi*dim));

    fprintf('=== (1) sigma x M grid: median |cos| on CEC2017 D=%d (random ~%.3f) ===\n', dim, randbase);
    fprintf('%-8s %-8s %-12s %-10s\n','sigma','M','median|cos|','medR2');
    pooled = [];  % [R2, cos, |gT|]
    for sg=sigmas
        for M=Ms
            acc=[];
            fit=struct('D',128,'sigma',sg,'lambda',1e-3,'k',M,'df',inf,'quality_min',-Inf);
            for F=Fs
                [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim);
                for s=seeds
                    KLSR_GRADLOG=[];
                    rng(s,'twister');
                    k=struct('tau',25,'p0',0.30,'p1',0.10,'variant','klsr','grad_diag',true,...
                             'fit',fit,'tr',struct('enable',true,'M',M,'radius',0.05));
                    CSO_KLSR(N,MaxIt,lb,ub,dt,fobj,k);
                    if ~isempty(KLSR_GRADLOG)
                        acc=[acc; KLSR_GRADLOG(:,2:4)]; %#ok<AGROW>
                        pooled=[pooled; KLSR_GRADLOG(:,2:4)]; %#ok<AGROW>
                    end
                end
            end
            fprintf('%-8.2f %-8d %-12.3f %-10.3f\n', sg, M, median(abs(acc(:,2))), median(acc(:,1)));
        end
    end

    fprintf('\n=== (2) cos stratified by true-gradient magnitude |gTrue| (pooled, %d fits) ===\n', size(pooled,1));
    gT=pooled(:,3); cs=abs(pooled(:,2));
    q=quantile(gT,[1/3 2/3]);
    lo=gT<=q(1); mid=gT>q(1)&gT<=q(2); hi=gT>q(2);
    fprintf('  |gTrue| LOW   (<= %.3g): median|cos|=%.3f  (n=%d)\n', q(1), median(cs(lo)), nnz(lo));
    fprintf('  |gTrue| MID           : median|cos|=%.3f  (n=%d)\n', median(cs(mid)), nnz(mid));
    fprintf('  |gTrue| HIGH  (>  %.3g): median|cos|=%.3f  (n=%d)\n', q(2), median(cs(hi)), nnz(hi));
    fprintf('  (random baseline |cos| ~ %.3f)\n', randbase);
end
