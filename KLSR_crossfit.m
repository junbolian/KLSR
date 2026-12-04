function out = KLSR_crossfit(X, y, c, lb, ub, gT, Drff, lambda)
% KLSR_crossfit  Fit alternative local surrogates on the OPERATOR'S OWN local
% design and compare their gradient direction with the true gradient.
%
% Reviewer-1 (round 2) point 2(d): apply the reliability diagnostic to
% Gaussian/RBF-type and polynomial surrogates under IDENTICAL sampling
% conditions as the deployed RFF ridge -- i.e. on the same k archived points
% near the incumbent that KLSR_fitModel actually used, not a fresh tight ball.
%
% Inputs
%   X   (k x d)  the picked archive points (ORIGINAL coordinates) used for the fit
%   y   (k x 1)  their objective values
%   c   (1 x d)  the mirror center (global best at the refit)
%   lb,ub        bounds (1 x d or scalar)
%   gT  (1 x d)  true gradient at c (central finite differences; supplied by host)
%   Drff,lambda  RFF feature count and ridge parameter (defaults 128, 1e-3)
%
% Output struct `out` with, for each surrogate s in {RFF, Quadratic, GP}:
%   out.cos.(s)    cos(gT, grad_s)      direction accuracy  (in [-1,1])
%   out.r2in.(s)   in-sample R^2        (on the fit points)
%   out.r2loo.(s)  leave-one-out R^2    (held-out generalization; answers 2(a))
% The three surrogates are fit on the SAME (X,y,c), so any difference is due to
% the model class, not the sampling design. GP uses a squared-exponential kernel
% whose length-scale and noise are chosen by marginal likelihood (so it is not
% crippled by an arbitrary fixed bandwidth), representing the GP / RBF-network
% kernel family; Quadratic represents local polynomial regression.

    if nargin < 7 || isempty(Drff),   Drff   = 128;  end
    if nargin < 8 || isempty(lambda), lambda = 1e-3; end

    X = double(X); y = double(y(:)); c = c(:)';
    [k, d] = size(X);
    if isscalar(lb), lb = lb*ones(1,d); end
    if isscalar(ub), ub = ub*ones(1,d); end
    lb = lb(:)'; ub = ub(:)'; rngv = max(ub - lb, eps);

    nT = max(norm(gT), eps);
    names = {'RFF','Quadratic','GP'};
    out.cos = struct(); out.r2in = struct(); out.r2loo = struct();
    for s = 1:3, out.cos.(names{s})=NaN; out.r2in.(names{s})=NaN; out.r2loo.(names{s})=NaN; end
    if k < d+3, return; end   % not enough points to fit (same guard as the operator)

    % ---- standardize to [0,1]^d (as the operator does) ----
    S  = (X - lb) ./ rngv;
    c0 = (c - lb) ./ rngv;

    % ========== 1) RFF ridge (same construction as deployed KLSR_fitModel) ==========
    Omega = randn(d,Drff);  b = 2*pi*rand(1,Drff);
    Phi = sqrt(2/Drff)*cos(S*Omega + b);               % k x D
    [w, r2in, r2loo] = ridge_fit(Phi, y, lambda);
    sc  = sqrt(2/Drff)*sin(c0*Omega + b);              % 1 x D
    g_s = -((w(:)'.*sc) * Omega.');                    % grad in standardized coords
    g_x = g_s ./ rngv;                                 % chain rule -> original coords
    out.cos.RFF  = dot(gT/nT, g_x/max(norm(g_x),eps));
    out.r2in.RFF = r2in;  out.r2loo.RFF = r2loo;

    % ========== 2) local quadratic (gradient = linear term) ==========
    Z = S - c0;                                        % centered standardized coords
    Aq = [ones(k,1), Z, Z.^2];
    [wq, r2inq, r2looq] = ridge_fit(Aq, y, lambda);
    gq_s = wq(2:d+1).';                                % grad in standardized coords at c0
    gq_x = gq_s ./ rngv;
    out.cos.Quadratic  = dot(gT/nT, gq_x/max(norm(gq_x),eps));
    out.r2in.Quadratic = r2inq;  out.r2loo.Quadratic = r2looq;

    % ========== 3) Gaussian process (SE kernel; length-scale & noise by marginal likelihood) ==========
    % Fair kernel baseline: instead of a fixed bandwidth, we select the SE
    % length-scale ell and the noise variance s2 by maximizing the log marginal
    % likelihood over a small grid, then use the GP posterior-mean gradient at c0.
    sqn = sum(Z.^2,2); D2 = max(sqn + sqn.' - 2*(Z*Z.'), 0);
    pos = D2(D2>0);
    if ~isempty(pos)
        dmed = sqrt(median(pos));                       % median pairwise distance (std. coords)
        vy   = var(y) + eps;
        ellG = dmed * [0.25 0.5 1 2 4 8];
        s2G  = vy   * [1e-4 1e-3 1e-2 1e-1 1];
        bestML = -inf; best = struct();
        yc = y - mean(y);                               % zero-mean GP
        for el = ellG
            K = exp(-D2/(2*el^2));
            for s2 = s2G
                A = K + s2*eye(k);
                [L,p] = chol(A,'lower'); if p>0, continue; end
                alpha = L.'\(L\yc);
                ll = -0.5*(yc.'*alpha) - sum(log(diag(L))) - 0.5*k*log(2*pi);
                if ll > bestML, bestML = ll; best.el=el; best.s2=s2; best.K=K; best.A=A; best.alpha=alpha; end
            end
        end
        if isfinite(bestML)
            el = best.el; K = best.K; A = best.A; alpha = best.alpha;
            yhg = mean(y) + K*alpha;  r2ing = r2_of(y, yhg);
            Ainv = A \ eye(k);
            hd = min(max(sum((K.*Ainv'),2),0), 1-1e-12); % H = K A^{-1}; H_ii = row_i(K).row_i(A^{-1})
            loo = (y - yhg) ./ (1 - hd);
            r2loog = r2_of(y, y - loo);
            d0 = exp(-sum(Z.^2,2)/(2*el^2));              % k(c0, S_i), since Z_{c0}=0
            gg_s = ((alpha.*d0).' * Z) / (el^2);          % grad_c0 of posterior mean
            gg_x = gg_s ./ rngv;
            out.cos.GP  = dot(gT/nT, gg_x/max(norm(gg_x),eps));
            out.r2in.GP = r2ing;  out.r2loo.GP = r2loog;
        end
    end
end

function [w, r2in, r2loo] = ridge_fit(A, y, lambda)
% Ridge fit of y on feature matrix A, with in-sample and leave-one-out R^2.
% LOO uses the closed form resid_i^{loo} = (y_i - yhat_i)/(1 - H_ii),
% H = A (A'A + lambda I)^{-1} A'.
    p = size(A,2);
    G = A.'*A + lambda*eye(p);
    w = G \ (A.'*y);
    yhat = A*w;
    r2in = r2_of(y, yhat);
    % leave-one-out hat diagonal without forming full H: H_ii = a_i (G^{-1}) a_i'
    AG = A / G;                 % = A * G^{-1}  (solve, not explicit inverse)
    Hii = sum(AG.*A, 2);
    Hii = min(max(Hii,0), 1-1e-12);
    loo = (y - yhat) ./ (1 - Hii);
    r2loo = r2_of(y, y - loo);
end

function r2 = r2_of(y, yhat)
    ss_tot = sum((y - mean(y)).^2) + eps;
    r2 = 1 - sum((y - yhat).^2)/ss_tot;
end
