function S27_cross_surrogate(dim, nCenters)
% Round-2 R1.2(d) -- REGIME 1 (well-placed local design).
% Companion to S28 (operator's own converged-archive conditions). Here we fit the
% SAME three surrogates (RFF ridge, local quadratic, marginal-likelihood GP) on a
% well-placed local design around generic centers, to show that under favourable
% sampling ALL three recover the gradient on smooth landscapes -- i.e. the models
% are not broken -- while on CEC2017 none of them does. This parallels the two
% regimes of the RFF diagnostic in Table 6 (smooth |cos|~0.99 vs CEC |cos|~0.1).
%
% Uses the shared helper KLSR_crossfit so the fitting is identical to S28; only the
% SAMPLING DESIGN differs (well-placed ball here vs the operator's archive in S28).
%
% Output: results_ablation/cross_surrogate_ideal_D<dim>.mat + printed table.

    if nargin<1||isempty(dim),      dim = 30; end
    if nargin<2||isempty(nCenters), nCenters = 40; end
    outDir = fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    rng(20260127);
    k = min(3*dim,200); rho = 0.05;   % local-ball half-width as fraction of (ub-lb)

    smoothName = {'Sphere','Rosenbrock','Rastrigin'};
    smoothFun  = {@(x)sum(x.^2,2), ...
                  @(x)sum(100*(x(:,2:end)-x(:,1:end-1).^2).^2 + (1-x(:,1:end-1)).^2,2), ...
                  @(x)sum(x.^2 - 10*cos(2*pi*x) + 10,2)};
    sLB = -5; sUB = 5;
    cecF = 1:30; cecF(cecF==2) = [];

    % acc.(group) rows: [cosRFF cosQuad cosGP r2inRFF r2inQuad r2inGP r2looRFF r2looQuad r2looGP]
    acc.smooth = zeros(0,9); acc.cec = zeros(0,9);

    fprintf('=== R1.2d cross-surrogate IDEAL (well-placed design) | D=%d | k=%d ===\n', dim, k);
    for fi = 1:numel(smoothFun)
        fobj = smoothFun{fi}; lb = sLB*ones(1,dim); ub = sUB*ones(1,dim);
        for c = 1:nCenters, acc.smooth(end+1,:) = one_center(fobj, lb, ub, dim, k, rho); end %#ok<AGROW>
        fprintf('  smooth %-11s done\n', smoothName{fi});
    end
    for Fi = cecF
        [lb,ub,dt,fobj] = Get_Functions_cec2017(Fi,dim); if isempty(dt)||dt~=dim, dt=dim; end
        lb = lb(:)'; ub = ub(:)'; if isscalar(lb), lb=lb*ones(1,dim); end; if isscalar(ub), ub=ub*ones(1,dim); end
        for c = 1:nCenters, acc.cec(end+1,:) = one_center(@(X)applyrows(fobj,X), lb, ub, dim, k, rho); end %#ok<AGROW>
        fprintf('  CEC2017 F%02d done\n', Fi);
    end

    save(fullfile(outDir,sprintf('cross_surrogate_ideal_D%d.mat',dim)),'acc','dim','k','rho');
    randbase = sqrt(2/(pi*dim));
    fprintf('\n=== IDEAL regime D=%d | random |cos| ~= %.3f ===\n', dim, randbase);
    sfx = {'RFF','Quadratic','GP'}; gn = {'smooth','cec'};
    for g = 1:2
        A = acc.(gn{g});
        fprintf('\n[%s] (%d designs)\n  %-10s  med|cos|   medR2in   medR2loo\n', upper(gn{g}), size(A,1), 'surrogate');
        for s = 1:3
            fprintf('  %-10s  %6.3f    %7.3f    %7.3f\n', sfx{s}, ...
                median(abs(A(:,s)),'omitnan'), median(A(:,3+s),'omitnan'), median(A(:,6+s),'omitnan'));
        end
    end
    fprintf('\nSaved: results_ablation/cross_surrogate_ideal_D%d.mat\n', dim);
end

function row = one_center(fobj, lb, ub, dim, k, rho)
% well-placed local design around a random center; true gradient by central diff
    rngv = ub - lb;
    c = lb + rand(1,dim).*rngv;
    X = c + (2*rand(k,dim)-1).*(rho.*rngv); X = min(max(X,lb),ub);
    y = fobj(X);
    gT = zeros(1,dim); h = 1e-3.*max(rngv,1);
    for j=1:dim
        xp=c; xm=c; xp(j)=min(c(j)+h(j),ub(j)); xm(j)=max(c(j)-h(j),lb(j));
        gT(j) = (fobj(xp)-fobj(xm))/max(xp(j)-xm(j),eps);
    end
    o = KLSR_crossfit(X, y, c, lb, ub, gT);
    row = [o.cos.RFF o.cos.Quadratic o.cos.GP, ...
           o.r2in.RFF o.r2in.Quadratic o.r2in.GP, ...
           o.r2loo.RFF o.r2loo.Quadratic o.r2loo.GP];
end

function y = applyrows(fobj, X)
    n = size(X,1); y = zeros(n,1);
    for i=1:n, y(i) = fobj(X(i,:)); end
end
