function S25_trigger_accept(dim, R)
% T4: trigger-rule and acceptance-rule ablation for the effective operator
% (stall-triggered opposition reflection), under an identical host (CSO), budget,
% and per-call allowance. We vary ONLY the trigger rule and the acceptance rule:
%   CSO_base            : plain CSO, no injection (reference)
%   anchor              : opposition reflection, triggered on the MOST-STALLED
%                         individuals, with MONOTONE acceptance (the deployed rule)
%   anchor_rand_target  : same opposition move and rate, but applied to RANDOM
%                         individuals instead of the most-stalled ones
%   anchor_accept_all   : same opposition move and trigger, but EVERY evaluated
%                         candidate is accepted (the monotone safeguard is removed)
%
% Output: results_ablation/raw_TRIGACC_D<dim>.mat  + printed summary.
    if nargin < 1 || isempty(dim), dim = 50; end
    if nargin < 2 || isempty(R),   R   = 30; end
    outDir = fullfile(pwd, "results_ablation"); if ~exist(outDir,"dir"), mkdir(outDir); end

    N = 100; funcs = 1:30; funcs(funcs==2) = []; MaxIt = floor(10000*dim/N);
    methods = {'CSO_base','anchor','anchor_rand_target','anchor_accept_all'}; nM = numel(methods);
    rng(20260127); seeds = randi(2^31-1, R, 1);   % same master seed as S23 (paired)
    best = nan(numel(funcs), nM, R);

    fprintf("=== T4 trigger/acceptance ablation | host=CSO | D=%d R=%d | %d funcs ===\n", dim, R, numel(funcs));
    for fi = 1:numel(funcs)
        F = funcs(fi); [lb,ub,dt,fobj] = Get_Functions_cec2017(F,dim); if isempty(dt)||dt~=dim, dt=dim; end
        for mi = 1:nM
            for r = 1:R
                rng(seeds(r),'twister');
                try
                    switch methods{mi}
                        case 'CSO_base',           b = CSO(N,MaxIt,lb,ub,dim,fobj);
                        case 'anchor',             b = CSO_MECH(N,MaxIt,lb,ub,dim,fobj,struct('mech','anchor'));
                        case 'anchor_rand_target', b = CSO_MECH(N,MaxIt,lb,ub,dim,fobj,struct('mech','anchor','rand_target',true,'only_on_stall',false));
                        case 'anchor_accept_all',  b = CSO_MECH(N,MaxIt,lb,ub,dim,fobj,struct('mech','anchor','accept_all',true));
                    end
                    if ~isfinite(b), b = Inf; end
                catch, b = Inf; end
                best(fi,mi,r) = b;
            end
        end
        med = squeeze(median(best(fi,:,:),3,'omitnan'));
        fprintf("F%02d ",F); for mi=1:nM, fprintf("%-11.3e",med(mi)); end; fprintf("\n");
        save(fullfile(outDir, sprintf("raw_TRIGACC_D%d.mat",dim)), "best","methods","funcs","dim","R","seeds");
    end

    med_all = median(best,3,'omitnan'); ranks = zeros(size(med_all));
    for f=1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,nM); rr(o)=1:nM; ranks(f,:)=rr; end
    mr = mean(ranks,1);
    fprintf("\n== mean rank (1=best) ==\n"); [sr,so]=sort(mr);
    for j=1:nM, fprintf("  %-20s %.2f\n", methods{so(j)}, sr(j)); end
    id = containers.Map(methods, num2cell(1:nM)); an = med_all(:,id('anchor'));
    for mi=1:nM
        if strcmp(methods{mi},'anchor'), continue; end
        v = med_all(:,mi);
        fprintf("  anchor vs %-20s : anchor better on %2d/%d, signrank p=%.4g\n", methods{mi}, sum(an<v), numel(an), signrank(an,v));
    end
    fprintf("Saved: %s\n", fullfile(outDir, sprintf("raw_TRIGACC_D%d.mat",dim)));
end
