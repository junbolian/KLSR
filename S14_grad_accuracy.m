function S14_grad_accuracy(dim, nSeed)
% R1.2: measure cos(true gradient, surrogate gradient) vs surrogate R^2 on the
% CEC2017 benchmark, under KLSR's actual local-fit conditions.
%
% For each function we run CSO_KLSR with grad_diag=true: the surrogate is fit on
% schedule (quality gate relaxed so the FULL R^2 range is sampled), and at each
% fit we log [t, R^2, cos(gTrue,gSurr), |gTrue|] via the global KLSR_GRADLOG.
%
% Output: results_ablation/grad_accuracy_D<dim>.mat  + printed summary.

    if nargin < 1 || isempty(dim),   dim   = 10; end
    if nargin < 2 || isempty(nSeed), nSeed = 3;  end

    outDir = fullfile(pwd, "results_ablation");
    if ~exist(outDir,"dir"), mkdir(outDir); end

    N = 100; funcs = 1:30; funcs(funcs==2) = [];
    MaxIt = floor(10000*dim / N);
    rng(20260127); seeds = randi(2^31-1, nSeed, 1);

    % relax the surrogate quality gate so low-R^2 fits are also logged
    fit = struct('D',128,'sigma',1.0,'lambda',1e-3,'k',min(3*dim,200),'df',inf,'quality_min',-Inf);

    global KLSR_GRADLOG; %#ok<GVMIS>
    all = [];   % [func, R2, cos, |gTrue|]

    fprintf("=== R1.2 gradient accuracy | D=%d | %d funcs x %d seeds ===\n", dim, numel(funcs), nSeed);
    for F = funcs
        [lb, ub, dt, fobj] = Get_Functions_cec2017(F, dim);
        if isempty(dt) || dt ~= dim, dt = dim; end
        for s = 1:nSeed
            KLSR_GRADLOG = [];
            rng(seeds(s), 'twister');
            k = struct('tau',25,'p0',0.30,'p1',0.10,'max_evals',2, ...
                       'variant','klsr','grad_diag',true,'fit',fit);
            try
                CSO_KLSR(N, MaxIt, lb, ub, dt, fobj, k);
            catch ME
                fprintf("  F%02d seed%d error: %s\n", F, s, ME.message);
            end
            if ~isempty(KLSR_GRADLOG)
                all = [all; [F*ones(size(KLSR_GRADLOG,1),1), KLSR_GRADLOG(:,2:4)]]; %#ok<AGROW>
            end
        end
    end

    save(fullfile(outDir, sprintf("grad_accuracy_D%d.mat", dim)), "all");

    if isempty(all)
        fprintf("No fits logged.\n"); return;
    end

    R2 = all(:,2); cs = all(:,3); acs = abs(cs);
    fprintf("\n-- overall (%d surrogate fits) --\n", size(all,1));
    fprintf("median R^2            = %.3f\n", median(R2));
    fprintf("median cos            = %.3f\n", median(cs));
    fprintf("median |cos|          = %.3f\n", median(acs));
    fprintf("frac cos>0            = %.2f\n", mean(cs>0));
    pr = corr(R2, acs); fprintf("corr(R^2, |cos|)      = %.3f\n", pr);

    hi = R2 >= 0.6;   % the operator's own quality gate
    fprintf("\n-- among fits with R^2>=0.6 (%.0f%% of fits) --\n", 100*mean(hi));
    if any(hi)
        fprintf("median |cos| (R2>=.6) = %.3f\n", median(acs(hi)));
        fprintf("median cos  (R2>=.6)  = %.3f\n", median(cs(hi)));
    end

    % reference: random unit vector in R^dim has E[|cos|] ~ sqrt(2/(pi*dim))
    fprintf("\nrandom-direction baseline E|cos| ~= %.3f  (dim=%d)\n", sqrt(2/(pi*dim)), dim);
    fprintf("Saved: %s\n", fullfile(outDir, sprintf("grad_accuracy_D%d.mat", dim)));
end
