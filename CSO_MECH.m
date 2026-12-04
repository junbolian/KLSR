function [gBestScore, gBest, cg_curve] = CSO_MECH(N, MaxIt, lb, ub, dim, fobj, kopt)
% CSO + redesigned structural-injection operator (KLSR_mech).
% Same stall-aware trigger / shared budget / monotone acceptance as CSO_KLSR,
% but the injected direction comes from a reliable structural signal (kopt.mech)
% instead of a local surrogate gradient. kopt.mech in
% {anchor, rand_reflect, momentum, lintrend, pca, de}.
    if isscalar(lb), lb = lb*ones(1,dim); end
    if isscalar(ub), ub = ub*ones(1,dim); end
    phi = 0.15; Vmax = 2.0;

    if nargin < 7 || isempty(kopt), kopt = struct; end
    if ~isfield(kopt,'p0'),        kopt.p0 = 0.30; end
    if ~isfield(kopt,'p1'),        kopt.p1 = 0.10; end
    if ~isfield(kopt,'stall_T'),   kopt.stall_T = 7; end
    if ~isfield(kopt,'only_on_stall'), kopt.only_on_stall = true; end
    if ~isfield(kopt,'quota'),     kopt.quota = 0.10; end
    if ~isfield(kopt,'alpha'),     kopt.alpha = [1 0.5 0.25]; end
    if ~isfield(kopt,'max_evals'), kopt.max_evals = 2; end
    if ~isfield(kopt,'bound_mode'),kopt.bound_mode = 'clip'; end
    if ~isfield(kopt,'arch_max'),  kopt.arch_max = 500; end
    if ~isfield(kopt,'warmup'),    kopt.warmup = max(100, round(0.02*MaxIt)); end
    if ~isfield(kopt,'mech'),      kopt.mech = 'anchor'; end
    if ~isfield(kopt,'arms'),      kopt.arms = {'anchor','de','lintrend'}; end
    if ~isfield(kopt,'diag'),      kopt.diag = false; end
    if ~isfield(kopt,'rand_target'), kopt.rand_target = false; end   % T4: trigger on random individuals instead of most-stalled
    if ~isfield(kopt,'accept_all'),  kopt.accept_all  = false; end   % T4: accept every evaluated candidate (drop monotone gate)
    nArms = numel(kopt.arms); aos_q = zeros(1,nArms); aos_n = zeros(1,nArms); aos_use = zeros(1,nArms);
    aos_eps = 0.15; aos_lr = 0.2; aos_scale = 0;   % aos_scale: decaying mean accepted improvement

    p_start = kopt.p0; p_end = kopt.p1; stall_T = kopt.stall_T;
    max_nfes = N + floor(N/2)*MaxIt; nfes = 0;

    X = repmat(lb,N,1) + rand(N,dim).*repmat(ub-lb,N,1);
    V = zeros(N,dim); F = zeros(N,1);
    for i=1:N, F(i) = fobj(X(i,:)); nfes = nfes+1; end
    pBest = X; pBestScore = F;
    [gBestScore, idx] = min(F); gBest = X(idx,:);
    gPrev = gBest; lastdir = zeros(1,dim);
    cg_curve = zeros(1,MaxIt);
    last_improve = ones(N,1);
    arch_X = zeros(0,dim); arch_F = zeros(0,1);
    for i=1:N, push_archive(X(i,:), F(i)); end

    for t = 1:MaxIt
        if nfes >= max_nfes, cg_curve(t:end) = gBestScore; break; end
        xMean = mean(X,1); stopFlag = false;

        p_trig = p_start + (t-1)/(MaxIt-1)*(p_end - p_start);
        quota = max(3, ceil(kopt.quota*N));
        if kopt.rand_target, idx_try = randperm(N, quota); else, [~,ord] = sort(t - last_improve,'descend'); idx_try = ord(1:quota); end

        perm = randperm(N); half = floor(N/2);
        A = perm(1:half); B = perm(half+1:2*half);
        for k = 1:half
            if nfes >= max_nfes, stopFlag = true; break; end
            i1 = A(k); i2 = B(k);
            if F(i1) <= F(i2), w = i1; l = i2; else, w = i2; l = i1; end
            r1 = rand(1,dim); r2 = rand(1,dim); r3 = rand(1,dim);
            V(l,:) = r1.*V(l,:) + r2.*(X(w,:)-X(l,:)) + phi*r3.*(xMean - X(l,:));
            V(l,:) = max(min(V(l,:),Vmax),-Vmax);
            Xcand = max(min(X(l,:)+V(l,:), ub), lb);
            Fcand = fobj(Xcand); nfes = nfes+1; push_archive(Xcand,Fcand);

            do_inj = (rand < p_trig) && ismember(l, idx_try) ...
                     && (~kopt.only_on_stall || (t - last_improve(l) >= stall_T));
            if do_inj
                remain = max_nfes - nfes;
                if remain > 0
                    if strcmpi(kopt.mech,'portfolio')
                        if any(aos_n==0), ai = find(aos_n==0,1);          % warm-up: try each arm once
                        elseif rand < aos_eps, ai = randi(nArms);          % explore
                        else, [~,ai] = max(aos_q); end                     % exploit
                        mech_i = kopt.arms{ai};
                    else
                        mech_i = kopt.mech; ai = 0;
                    end
                    Fbefore = Fcand;
                    o = struct('mech',mech_i,'alpha',kopt.alpha, ...
                               'max_evals',min(kopt.max_evals,remain),'fx',Fcand,'bound',kopt.bound_mode, ...
                               'accept_all',kopt.accept_all);
                    [x2,f2,ev] = KLSR_mech(Xcand, gBest, gPrev, lastdir, arch_X, arch_F, lb, ub, fobj, o);
                    nfes = nfes + ev;
                    acc = kopt.accept_all || (f2 < Fcand);
                    if acc, Xcand = x2; Fcand = f2; push_archive(Xcand,Fcand); end
                    if ai > 0   % update the bandit (scale-free reward: improvement vs typical accepted improvement)
                        r = 0;
                        if acc
                            imp = Fbefore - f2;
                            aos_scale = (1-0.05)*aos_scale + 0.05*imp;
                            r = min(1, imp/(aos_scale + eps));   % ~1 for typical, ->1 for large improvements
                        end
                        aos_q(ai) = (1-aos_lr)*aos_q(ai) + aos_lr*r;
                        aos_n(ai) = aos_n(ai) + 1; aos_use(ai) = aos_use(ai) + acc;
                    end
                end
            end

            X(l,:) = Xcand; F(l) = Fcand;
            if F(l) < pBestScore(l), pBestScore(l) = F(l); pBest(l,:) = X(l,:); last_improve(l) = t; end
            if F(l) < gBestScore
                newdir = X(l,:) - gBest;                 % improvement step direction
                if any(newdir), lastdir = newdir/max(norm(newdir),eps); end
                gPrev = gBest; gBestScore = F(l); gBest = X(l,:);
            end
        end
        if stopFlag, cg_curve(t:end) = gBestScore; break; end
        cg_curve(t) = gBestScore;
    end

    if kopt.diag && strcmpi(kopt.mech,'portfolio')
        fprintf('[AOS] '); for a=1:nArms, fprintf('%s:n=%d,acc=%d,q=%.3f  ', kopt.arms{a}, aos_n(a), aos_use(a), aos_q(a)); end; fprintf('\n');
    end

    function push_archive(xrow,fval)
        if size(arch_X,1) < kopt.arch_max
            arch_X(end+1,:) = xrow; arch_F(end+1,1) = fval;
        else
            arch_X = [arch_X(2:end,:); xrow]; arch_F = [arch_F(2:end); fval];
        end
    end
end
