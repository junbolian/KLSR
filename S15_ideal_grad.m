function S15_ideal_grad()
% "Ideal conditions" test: can RFF-KRR recover the local gradient DIRECTION given
% generous, well-placed samples? Decides fixable (redesign) vs hopeless (reframe).
% Uses analytic functions with CLOSED-FORM gradients (no finite-diff error) and
% the SAME fitter the paper uses (KLSR_fitModel). Domain [-5,5]^d.

    funcs = {'sphere','rosenbrock','rastrigin'};
    dims  = [2 5 10 30];
    Ms    = [50 200 1000];         % local samples (KLSR itself uses ~min(3d,200))
    rads  = [0.10 0.02];           % neighborhood half-width as fraction of range
    nCtr  = 20;

    rng(7);
    fprintf('=== ideal-conditions gradient recovery: median |cos(true, surrogate)| ===\n');
    fprintf('(closed-form gradients; %d centers x %d funcs per cell; higher=better, ~rand baseline = bad)\n\n', nCtr, numel(funcs));
    fprintf('%-5s %-6s %-7s %-8s %-12s\n','dim','M','radius','|cos|','rand E|cos|');
    for d = dims
        lb = -5*ones(1,d); ub = 5*ones(1,d); rngb = ub-lb;
        for M = Ms
            for rad = rads
                acc = [];
                for fi = 1:numel(funcs)
                    fn = funcs{fi};
                    for c = 1:nCtr
                        ctr = lb + rand(1,d).*(ub-lb);
                        ctr = min(max(ctr, lb+0.05*rngb), ub-0.05*rngb);
                        Xs = ctr + (rand(M,d)-0.5)*2 .* (rad*rngb);
                        Xs = min(max(Xs, lb), ub);
                        Fv = anyf(fn, Xs);
                        fit = struct('D',128,'sigma',1.0,'lambda',1e-3,'k',M,'df',inf,'quality_min',-Inf);
                        model = KLSR_fitModel(struct('X',Xs,'F',Fv), ctr, lb, ub, fit);
                        if ~isfield(model,'n') || isempty(model.n) || ~any(model.n), continue; end
                        gT = anyg(fn, ctr); ng = norm(gT); if ng < eps, continue; end
                        acc(end+1) = abs(dot(gT/ng, model.n(:)'/max(norm(model.n),eps))); %#ok<AGROW>
                    end
                end
                fprintf('%-5d %-6d %-7.2f %-8.3f %-12.3f\n', d, M, rad, median(acc), sqrt(2/(pi*d)));
            end
        end
        fprintf('\n');
    end
end

function y = anyf(fn, X)
    switch fn
        case 'sphere',     y = sum(X.^2,2);
        case 'rosenbrock', y = sum(100*(X(:,2:end)-X(:,1:end-1).^2).^2 + (1-X(:,1:end-1)).^2, 2);
        case 'rastrigin',  y = 10*size(X,2) + sum(X.^2 - 10*cos(2*pi*X), 2);
    end
end

function g = anyg(fn, x)
    switch fn
        case 'sphere', g = 2*x;
        case 'rosenbrock'
            d = numel(x); g = zeros(1,d);
            for i=1:d-1
                g(i)   = g(i)   - 400*x(i)*(x(i+1)-x(i)^2) - 2*(1-x(i));
                g(i+1) = g(i+1) + 200*(x(i+1)-x(i)^2);
            end
        case 'rastrigin', g = 2*x + 20*pi*sin(2*pi*x);
    end
end
