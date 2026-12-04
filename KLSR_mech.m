function [x_new, f_new, extra_evals] = KLSR_mech(x, g, gprev, lastdir, AX, AF, lb, ub, fobj, o)
% KLSR_mech  Redesigned injection: same budget/monotone-acceptance framework as
% KLSR, but the search direction comes from RELIABLE structural signals instead
% of a local surrogate gradient (which was shown to be ~random on rugged CEC2017).
%
% Mechanisms (o.mech):
%   'anchor'       : reflect across the global best,  y = 2g - x           (bar to beat)
%   'rand_reflect' : reflection with a random hyperplane normal
%   'momentum'     : extrapolate the last global-best improvement direction
%   'lintrend'     : descent along a robust weighted LINEAR-regression trend over the elite archive
%   'pca'          : explore along the principal axis of the elite archive (both signs)
%   'de'           : differential injection, y = x + F*(x_r1 - x_r2) from the archive
%
% Inputs: x(1xd) stalled point; g(1xd) global best; gprev(1xd) previous global best;
%   lastdir(1xd) unit direction of the last gBest improvement (or []); AX(mxd)/AF(mx1) archive.
% o fields: .mech .alpha(scales) .max_evals .fx .bound
    d = numel(x); x = x(:)';
    if isscalar(lb), lb = repmat(lb,1,d); end
    if isscalar(ub), ub = repmat(ub,1,d); end
    if ~isfield(o,'alpha'),     o.alpha = [1 0.5 0.25]; end
    if ~isfield(o,'max_evals'), o.max_evals = 2; end
    if ~isfield(o,'bound'),     o.bound = 'clip'; end
    if ~isfield(o,'accept_all'),o.accept_all = false; end
    if ~isfield(o,'fx') || isempty(o.fx), fx = fobj(x); base = 1; else, fx = o.fx; base = 0; end

    extra_evals = base;  x_best = x; f_best = fx;
    rngv = max(ub - lb, eps);
    cand = {};

    % characteristic local scale from the elite archive (for step lengths)
    klite = min(max(10, 5*d), size(AX,1));
    if size(AX,1) >= 5
        [~,ord] = sort(AF,'ascend'); E = AX(ord(1:klite),:);
        Lscale = mean(std(E,0,1)) + eps;
    else
        E = AX; Lscale = 0.1*mean(rngv);
    end

    switch lower(o.mech)
        case 'anchor'
            for a = o.alpha, cand{end+1} = clip(g + a*(g - x), lb, ub); end %#ok<AGROW>

        case 'rand_reflect'
            for a = o.alpha
                nr = randn(1,d); nr = nr/max(norm(nr),eps);
                dd = dot(x - g, nr);
                cand{end+1} = clip(x - 2*a*dd*nr, lb, ub); %#ok<AGROW>
            end

        case 'momentum'
            if ~isempty(lastdir) && any(lastdir)
                u = lastdir(:)'/max(norm(lastdir),eps);
                for a = o.alpha, cand{end+1} = clip(g + a*Lscale*u, lb, ub); end %#ok<AGROW>
            elseif ~isempty(gprev) && any(g-gprev)
                u = (g-gprev)/max(norm(g-gprev),eps);
                for a = o.alpha, cand{end+1} = clip(g + a*Lscale*u, lb, ub); end %#ok<AGROW>
            end

        case 'lintrend'
            if size(E,1) >= d+2
                S = (E - lb)./rngv; y = AF(ord(1:size(E,1)));
                A = [ones(size(S,1),1) S];
                w = (A.'*A + 1e-6*eye(d+1)) \ (A.'*y);
                b_s = w(2:end).';  b_x = b_s ./ rngv;         % gradient in original space
                if norm(b_x) > 1e-12
                    u = -b_x/norm(b_x);                        % descent direction
                    for a = o.alpha, cand{end+1} = clip(x + a*Lscale*u, lb, ub); end %#ok<AGROW>
                end
            end

        case 'pca'
            if size(E,1) >= d+1
                C = cov(E); [V,D2] = eig((C+C.')/2);
                [~,mi] = max(diag(D2)); v = V(:,mi).'; v = v/max(norm(v),eps);
                c0 = mean(E,1);
                for a = o.alpha
                    cand{end+1} = clip(c0 + a*Lscale*v, lb, ub); %#ok<AGROW>
                    cand{end+1} = clip(c0 - a*Lscale*v, lb, ub); %#ok<AGROW>
                end
            end

        case 'de'
            m = size(AX,1);
            if m >= 3
                for a = o.alpha
                    r = randperm(m,2);
                    cand{end+1} = clip(x + a*(AX(r(1),:) - AX(r(2),:)), lb, ub); %#ok<AGROW>
                end
            end

        case 'restart'   % random reinitialization of the stalled individual (random immigrant)
            for a = o.alpha
                cand{end+1} = clip(lb + rand(1,d).*(ub-lb), lb, ub); %#ok<AGROW>
            end

        case 'diversity' % reflect the stalled individual across the population centroid (diversity-preserving)
            if size(AX,1) >= 1
                nn = min(size(AX,1),200); xmean = mean(AX(end-nn+1:end,:),1);
                for a = o.alpha
                    cand{end+1} = clip(x + 2*a*(xmean - x), lb, ub); %#ok<AGROW>
                end
            end

        case 'restart_gauss' % R1 round-2 point 7: informed reinitialization -- Gaussian immigrant around the
                             % global best (a more sophisticated restart than a uniform random immigrant)
            for a = o.alpha
                cand{end+1} = clip(g + a*0.30.*rngv.*randn(1,d), lb, ub); %#ok<AGROW>
            end

        case 'quasi_oppo'    % R1 round-2 point 7: quasi-opposition-based learning (Rahnamayan et al.) --
                             % an established diversity/OBL remedy, distinct from the p/g anchor reflection
            oppo = lb + ub - x; m = 0.5*(lb + ub);
            for a = o.alpha
                q = m + a.*rand(1,d).*(oppo - m);
                cand{end+1} = clip(q, lb, ub); %#ok<AGROW>
            end

        otherwise
            error('KLSR_mech:unknownMech','Unknown mech: %s', o.mech);
    end

    budget = o.max_evals;
    bestCandF = inf; bestCandX = [];
    for t = 1:numel(cand)
        if budget <= 0, break; end
        fy = fobj(cand{t}); budget = budget - 1; extra_evals = extra_evals + 1;
        if fy < bestCandF, bestCandF = fy; bestCandX = cand{t}; end
        if fy < f_best,    f_best    = fy; x_best    = cand{t}; end
    end
    if o.accept_all && ~isempty(bestCandX)
        x_new = bestCandX; f_new = bestCandF;   % accept-all: adopt best evaluated candidate even if worse than incumbent
    else
        x_new = x_best; f_new = f_best;          % monotone: best of incumbent and candidates
    end
end

function y = clip(y, lb, ub), y = max(min(y, ub), lb); end
