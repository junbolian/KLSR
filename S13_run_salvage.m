function S13_run_salvage(dim, R)
% SALVAGE test: can the surrogate level-set geometry add value once it no longer
% crowds out the effective global-best anchor move (2g-x)?
%
% Variants (host=CSO, faithful max_evals=2, identical trigger/budget/acceptance):
%   anchor    : {2p-x, 2g-x}                  (best variant in the main ablation)
%   gbest     : {2g-x} only                   (is the global-best reflection the whole story?)
%   gbest_geo : {2g-x, surrogate reflections} (SALVAGE: keep 2g-x, add geometry in the spare slot)
%   klsr      : deployed (geometry first, then anchor) -- reference
%   klsr_pure : geometry only                 -- reference
%
% Key same-budget comparison: gbest_geo vs anchor  (geometry vs 2p-x as the companion to 2g-x)
% Output: results_ablation/raw_SALVAGE_CSO_D<dim>.mat

    if nargin < 1 || isempty(dim), dim = 30; end
    if nargin < 2 || isempty(R),   R   = 30; end

    outDir = fullfile(pwd, "results_ablation");
    if ~exist(outDir,"dir"), mkdir(outDir); end

    N      = 100;
    funcs  = 1:30;  funcs(funcs==2) = [];
    MaxFEs = 10000 * dim;
    MaxIt  = floor(MaxFEs / N);
    kbase  = struct('tau',25,'p0',0.30,'p1',0.10,'max_evals',2);

    variants = {"anchor","gbest","gbest_geo","klsr","klsr_pure"};
    V = numel(variants);

    rng(20260127); seeds = randi(2^31-1, R, 1);

    fprintf("=== SALVAGE | host=CSO D=%d N=%d MaxIt=%d R=%d | %d funcs | max_evals=2 ===\n", ...
            dim, N, MaxIt, R, numel(funcs));
    fprintf("Variants: %s\n\n", strjoin(string(variants)," "));

    best = nan(numel(funcs), V, R);
    logPath = fullfile(outDir, "error_log_salvage.txt");

    for fi = 1:numel(funcs)
        F = funcs(fi);
        [lb, ub, dtrue, fobj] = Get_Functions_cec2017(F, dim);
        if isempty(dtrue) || dtrue ~= dim, dtrue = dim; end
        for vi = 1:V
            v = char(variants{vi});
            for r = 1:R
                rng(seeds(r), 'twister');
                try
                    k = kbase; k.variant = v;
                    bs = CSO_KLSR(N, MaxIt, lb, ub, dtrue, fobj, k);
                    if ~isfinite(bs), error("nonfinite"); end
                    best(fi, vi, r) = bs;
                catch ME
                    best(fi, vi, r) = Inf;
                    fid = fopen(logPath, "a");
                    if fid ~= -1, fprintf(fid, "%s F%02d %s seed=%d : %s\n", datestr(now,31), F, v, seeds(r), ME.message); fclose(fid); end
                end
            end
        end
        med = squeeze(median(best(fi,:,:), 3, 'omitnan'));
        fprintf("F%02d ", F); for vi = 1:V, fprintf("%-12.4e", med(vi)); end; fprintf("\n");
    end

    meta = struct('dim',dim,'N',N,'MaxIt',MaxIt,'R',R,'funcs',funcs,'variants',{variants},'seeds',seeds,'max_evals',2);
    save(fullfile(outDir, sprintf("raw_SALVAGE_CSO_D%d.mat", dim)), "best", "meta");

    % summary: mean rank + key Wilcoxon (gbest_geo vs anchor, gbest_geo vs gbest)
    med_all = median(best, 3, 'omitnan'); ranks = zeros(size(med_all));
    for f = 1:size(med_all,1), [~,o]=sort(med_all(f,:)); rr=zeros(1,V); rr(o)=1:V; ranks(f,:)=rr; end
    mr = mean(ranks,1);
    fprintf("\n== mean rank (1=best) ==\n"); [sr,so]=sort(mr);
    for j=1:V, fprintf("  %-11s %.2f\n", char(variants{so(j)}), sr(j)); end

    idx = containers.Map(cellfun(@char,variants,'uni',0), num2cell(1:V));
    if exist('signrank','file')
        gg=med_all(:,idx('gbest_geo')); an=med_all(:,idx('anchor')); gb=med_all(:,idx('gbest'));
        fprintf("\n== key tests (Wilcoxon signed-rank on medians) ==\n");
        fprintf("gbest_geo vs anchor: geo better on %d/%d, p=%.4g\n", sum(gg<an), numel(gg), signrank(gg,an));
        fprintf("gbest_geo vs gbest : geo better on %d/%d, p=%.4g\n", sum(gg<gb), numel(gg), signrank(gg,gb));
    end
    fprintf("\nSaved: %s\n", fullfile(outDir, sprintf("raw_SALVAGE_CSO_D%d.mat", dim)));
end
