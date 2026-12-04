function S11_run_ablation(dim, R)
% Geometry / component ablation for the KLSR reflection proposal (Reviewer R1.1, R3.2, R3.3, R5.4).
%
% Under an IDENTICAL host (CSO), trigger schedule, per-call budget and monotone
% acceptance, only the reflection PROPOSAL is varied:
%   CSO_base     : plain CSO, no KLSR injection (reference)
%   klsr         : deployed operator (surrogate level-set reflection + p/g fallback)
%   klsr_pure    : surrogate level-set reflection ONLY (no fallback)
%   rand_reflect : reflection across a hyperplane with a RANDOM normal
%   rand_perturb : isotropic Gaussian step, matched scale, no hyperplane
%   anchor       : symmetric reflection about personal/global best only
%   grad_step    : descent step along the surrogate gradient (no reflection)
%
% Faithful setting: max_evals = 2 (what the deployed operator effectively used).
% Output: results_ablation/raw_ABLATION_CSO_D<dim>.mat  and a printed summary.

    if nargin < 1 || isempty(dim), dim = 30; end
    if nargin < 2 || isempty(R),   R   = 30; end

    outDir = fullfile(pwd, "results_ablation");
    if ~exist(outDir,"dir"), mkdir(outDir); end

    N      = 100;
    funcs  = 1:30;  funcs(funcs==2) = [];     % exclude F02 (unstable), as in S6
    MaxFEs = 10000 * dim;
    MaxIt  = floor(MaxFEs / N);

    % KLSR faithful params
    kbase = struct('tau',50,'p0',0.30,'p1',0.10,'max_evals',2);

    variants = {"CSO_base","klsr","klsr_pure","rand_reflect","rand_perturb","anchor","grad_step"};
    V = numel(variants);

    % identical seeds across all variants (paired)
    master_seed = 20260127;  rng(master_seed);
    seeds = randi(2^31-1, R, 1);

    fprintf("============================================================\n");
    fprintf("KLSR geometry ablation | host=CSO | D=%d N=%d MaxIt=%d R=%d\n", dim, N, MaxIt, R);
    fprintf("Functions: %d (exclude F02) | max_evals=2 (faithful)\n", numel(funcs));
    fprintf("Variants: %s\n", strjoin(string(variants)," "));
    fprintf("============================================================\n\n");

    best = nan(numel(funcs), V, R);   % final best fitness
    logPath = fullfile(outDir, "error_log_ablation.txt");

    for fi = 1:numel(funcs)
        F = funcs(fi);
        [lb, ub, dtrue, fobj] = Get_Functions_cec2017(F, dim);
        if isempty(dtrue) || dtrue ~= dim, dtrue = dim; end

        for vi = 1:V
            v = char(variants{vi});
            for r = 1:R
                rng(seeds(r), 'twister');
                try
                    if strcmp(v, "CSO_base")
                        bs = CSO(N, MaxIt, lb, ub, dtrue, fobj);
                    else
                        k = kbase; k.variant = v;
                        bs = CSO_KLSR(N, MaxIt, lb, ub, dtrue, fobj, k);
                    end
                    if ~isfinite(bs), error("nonfinite"); end
                    best(fi, vi, r) = bs;
                catch ME
                    best(fi, vi, r) = Inf;
                    fid = fopen(logPath, "a");
                    if fid ~= -1
                        fprintf(fid, "%s F%02d %s seed=%d : %s\n", datestr(now,31), F, v, seeds(r), ME.message);
                        fclose(fid);
                    end
                end
            end
        end

        % per-function median row
        med = squeeze(median(best(fi,:,:), 3, 'omitnan'));
        fprintf("F%02d ", F);
        for vi = 1:V, fprintf("%-12.4e", med(vi)); end
        fprintf("\n");
    end

    % ---- save ----
    meta = struct('dim',dim,'N',N,'MaxIt',MaxIt,'R',R,'funcs',funcs, ...
                  'variants',{variants},'seeds',seeds,'max_evals',2);
    save(fullfile(outDir, sprintf("raw_ABLATION_CSO_D%d.mat", dim)), "best", "meta");

    % ---- summary: median-of-medians rank across functions ----
    med_all = median(best, 3, 'omitnan');          % funcs x V
    ranks   = zeros(size(med_all));
    for fi = 1:size(med_all,1)
        [~,ord] = sort(med_all(fi,:),'ascend');    % 1 = best (smallest)
        rr = zeros(1,V); rr(ord) = 1:V; ranks(fi,:) = rr;
    end
    meanRank = mean(ranks,1);

    fprintf("\n==== mean rank across %d functions (1=best) ====\n", numel(funcs));
    [sr, so] = sort(meanRank,'ascend');
    for j = 1:V
        fprintf("  %-13s  meanRank=%.2f\n", char(variants{so(j)}), sr(j));
    end
    fprintf("\nSaved: %s\n", fullfile(outDir, sprintf("raw_ABLATION_CSO_D%d.mat", dim)));
end
