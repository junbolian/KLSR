function uav_ablation(nRuns)
% Geometry ablation on the UAV path-planning objective (S1 config, dim=8, MaxIt=400).
% Uses the fixed, variant-enabled CSO_KLSR from the main repo; faithful defaults
% (warmup=100<MaxIt=400 so the surrogate DOES fire here). Only the reflection
% proposal varies: anchor / klsr_pure / rand_reflect / rand_perturb / klsr / CSO_base.
    if nargin<1||isempty(nRuns), nRuns=30; end
    UAVROOT='D:\paper\KLSR\KLSR_applications_1dcab82\KLSR_applications_1dcab82\UAV';
    addpath(genpath(UAVROOT));      % fun / IsPathOk / GetThePathLine ... (+ UAV/alg)
    addpath('D:\paper\KLSR');       % put fixed CSO/CSO_KLSR/KLSR/KLSR_fitModel on TOP

    NodesNumber=4; dim=2*NodesNumber;
    startPoint=[0,0,20]; endPoint=[200,200,20];
    ThreatAreaPostion=[65,78;86,92;102,118;120,132;138,152;156,168;175,188];
    ThreatAreaRadius=[11;12;9;10;13;10;9];
    lb=[zeros(1,NodesNumber), zeros(1,NodesNumber)];
    ub=[200*ones(1,NodesNumber), 50*ones(1,NodesNumber)];
    fobj=@(x) fun(x,NodesNumber,startPoint,endPoint,ThreatAreaPostion,ThreatAreaRadius);

    N=30; MaxIt=400;
    variants={'CSO_base','anchor','rand_reflect','rand_perturb','klsr_pure','klsr'};
    nV=numel(variants); best=nan(nRuns,nV);

    for r=1:nRuns
        for v=1:nV
            rng(r,'twister');   % same seed across variants (paired)
            vn=variants{v};
            if strcmp(vn,'CSO_base')
                g=CSO(N,MaxIt,lb,ub,dim,fobj);
            else
                k=struct('variant',vn);   % faithful defaults (max_evals=2, warmup=100, tau=50, ...)
                g=CSO_KLSR(N,MaxIt,lb,ub,dim,fobj,k);
            end
            best(r,v)=g;
        end
        fprintf('run %2d: ',r); for v=1:nV, fprintf('%s=%.3f ',variants{v},best(r,v)); end; fprintf('\n');
    end

    fprintf('\n=== UAV path cost (%d runs, dim=%d) ===\n', nRuns, dim);
    med=median(best,1,'omitnan'); mu=mean(best,1,'omitnan');
    [~,so]=sort(med);
    for j=1:nV, v=so(j); fprintf('  %-13s median=%.4f mean=%.4f\n',variants{v},med(v),mu(v)); end
    id=containers.Map(variants,num2cell(1:nV));
    kp=best(:,id('klsr_pure')); kl=best(:,id('klsr')); an=best(:,id('anchor')); rr=best(:,id('rand_reflect'));
    if exist('signrank','file')
        fprintf('\nklsr_pure vs anchor      : geo better on %d/%d, p=%.4g\n', sum(kp<an),nRuns,signrank(kp,an));
        fprintf('klsr_pure vs rand_reflect: geo better on %d/%d, p=%.4g\n', sum(kp<rr),nRuns,signrank(kp,rr));
        fprintf('klsr      vs anchor      : full better on %d/%d, p=%.4g\n', sum(kl<an),nRuns,signrank(kl,an));
    end
    save(fullfile('D:\paper\KLSR\results_ablation','raw_UAV_ablation.mat'),'best','variants');
end
