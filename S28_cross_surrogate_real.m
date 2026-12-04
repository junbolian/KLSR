function S28_cross_surrogate_real(dim, nSeed)
% Round-2 R1.2(d): apply the Table-6 reliability diagnostic to ALTERNATIVE local
% surrogates (a marginal-likelihood Gaussian process and a local quadratic)
% under the deployed operator's OWN fitting conditions -- the scattered archive
% near the incumbent -- NOT a fresh tight local ball. At each real surrogate fit
% inside a CSO_KLSR run we fit RFF (reference), quadratic, and GP on the IDENTICAL
% picked design and log cos(true,model-grad), in-sample R^2 and leave-one-out R^2.
%
% Also answers R1.2(a): the leave-one-out R^2 is an out-of-sample measure.
%
% Landscapes: smooth analytic (Sphere, Rosenbrock, Rastrigin) and CEC2017, both
% run through the SAME host so the archive dynamics are identical in kind.
%
% Output: results_ablation/cross_surrogate_real_D<dim>.mat (+ printed summary).

    if nargin < 1 || isempty(dim),   dim   = 30; end
    if nargin < 2 || isempty(nSeed), nSeed = 5;  end

    outDir = fullfile(pwd,'results_ablation');
    if ~exist(outDir,'dir'), mkdir(outDir); end

    N = 100; MaxIt = floor(10000*dim/N);
    rng(20260127); seeds = randi(2^31-1, nSeed, 1);

    % relaxed gate + keep the picked design so the host can refit alternatives
    fit = struct('D',128,'sigma',1.0,'lambda',1e-3,'k',min(3*dim,200), ...
                 'df',inf,'quality_min',-Inf,'keep_design',true);

    global KLSR_CROSSLOG; %#ok<GVMIS>
    % columns of `all`: [group func cosRFF cosQuad cosGP r2inRFF r2inQuad r2inGP r2looRFF r2looQuad r2looGP |gT|]
    all = zeros(0,12);

    % ---- smooth analytic landscapes (group = 1) ----
    sName = {'Sphere','Rosenbrock','Rastrigin'};
    sFun  = {@(x)sum(x.^2,2), ...
             @(x)sum(100*(x(2:end)-x(1:end-1).^2).^2 + (1-x(1:end-1)).^2), ...
             @(x)sum(x.^2 - 10*cos(2*pi*x) + 10)};
    sLB = -5*ones(1,dim); sUB = 5*ones(1,dim);

    fprintf('=== R1.2d cross-surrogate (real conditions) | D=%d | %d seeds ===\n', dim, nSeed);
    for fi = 1:numel(sFun)
        fobj = sFun{fi};
        for s = 1:nSeed
            KLSR_CROSSLOG = [];
            rng(seeds(s),'twister');
            k = struct('tau',25,'p0',0.30,'p1',0.10,'max_evals',2,'variant','klsr', ...
                       'grad_diag',true,'cross_diag',true,'fit',fit);
            try CSO_KLSR(N, MaxIt, sLB, sUB, dim, fobj, k);
            catch ME, fprintf('  smooth %s seed%d: %s\n', sName{fi}, s, ME.message); end
            all = append_log(all, 1, fi, KLSR_CROSSLOG);
        end
        fprintf('  smooth %-11s done\n', sName{fi});
    end

    % ---- CEC2017 (group = 2) ----
    funcs = 1:30; funcs(funcs==2) = [];
    for F = funcs
        [lb, ub, dt, fobj] = Get_Functions_cec2017(F, dim);
        if isempty(dt) || dt ~= dim, dt = dim; end
        for s = 1:nSeed
            KLSR_CROSSLOG = [];
            rng(seeds(s),'twister');
            k = struct('tau',25,'p0',0.30,'p1',0.10,'max_evals',2,'variant','klsr', ...
                       'grad_diag',true,'cross_diag',true,'fit',fit);
            try CSO_KLSR(N, MaxIt, lb, ub, dt, fobj, k);
            catch ME, fprintf('  F%02d seed%d: %s\n', F, s, ME.message); end
            all = append_log(all, 2, F, KLSR_CROSSLOG);
        end
        fprintf('  CEC2017 F%02d done (%d fits total)\n', F, size(all,1));
    end

    save(fullfile(outDir, sprintf('cross_surrogate_real_D%d.mat', dim)), 'all', 'dim', 'nSeed');
    summarize(all, dim);
end

function all = append_log(all, grp, fid, LOG)
    if isempty(LOG), return; end
    m = size(LOG,1);
    % LOG cols: [t cosR cosQ cosG r2inR r2inQ r2inG r2looR r2looQ r2looG |gT|]
    all = [all; [grp*ones(m,1), fid*ones(m,1), LOG(:,2:11)]]; %#ok<AGROW>
end

function summarize(all, dim)
    if isempty(all), fprintf('No fits logged.\n'); return; end
    randbase = sqrt(2/(pi*dim));
    fprintf('\n=== summary D=%d | random-direction E|cos| ~= %.3f ===\n', dim, randbase);
    gnames = {'SMOOTH','CEC2017'};
    sfx = {'RFF','Quadratic','GP'};
    for g = 1:2
        A = all(all(:,1)==g,:);
        if isempty(A), continue; end
        fprintf('\n[%s]  (%d fits)\n', gnames{g}, size(A,1));
        fprintf('  %-10s   med|cos|    medR2in     medR2loo\n','surrogate');
        for s = 1:3
            cosc = abs(A(:,2+s));       % cols 3,4,5
            r2in = A(:,5+s);            % cols 6,7,8
            r2lo = A(:,8+s);            % cols 9,10,11
            fprintf('  %-10s   %6.3f      %8.3f    %8.3f\n', sfx{s}, ...
                median(cosc,'omitnan'), median(r2in,'omitnan'), median(r2lo,'omitnan'));
        end
    end
    fprintf('\nSaved: results_ablation/cross_surrogate_real_D%d.mat\n', dim);
end
