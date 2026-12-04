function S16_where_geometry_helps(dim)
% Honest "where does the geometry actually help?" analysis on the main ablation.
% Per-function paired Wilcoxon signed-rank (across the R paired runs) with Holm
% correction across functions (R1.4). Tests, per function:
%   (a) klsr_pure vs CSO_base     -> does pure geometry beat doing nothing?
%   (b) klsr_pure vs rand_reflect -> does LEARNED geometry beat a RANDOM normal? (the real test)
%   (c) klsr      vs anchor       -> does the full operator beat the anchor fallback?
    if nargin<1||isempty(dim), dim=30; end
    L = load(fullfile('results_ablation',sprintf('raw_ABLATION_CSO_D%d.mat',dim)));
    best = L.best; v = cellfun(@char,L.meta.variants,'uni',0); funcs = L.meta.funcs;
    id = containers.Map(v, num2cell(1:numel(v)));
    nF = numel(funcs);

    tests = {'klsr_pure','CSO_base'; 'klsr_pure','rand_reflect'; 'klsr','anchor'};
    for ti = 1:size(tests,1)
        A = id(tests{ti,1}); B = id(tests{ti,2});
        p = nan(nF,1); win = false(nF,1); ratio = nan(nF,1);
        for f = 1:nF
            a = squeeze(best(f,A,:)); b = squeeze(best(f,B,:));
            ok = isfinite(a)&isfinite(b);
            if nnz(ok)>5, p(f) = signrank(a(ok),b(ok)); end
            ma = median(a(ok)); mb = median(b(ok));
            win(f) = ma < mb;              % A better (smaller)
            ratio(f) = mb / max(ma,eps);   % >1 means A better by that factor
        end
        % Holm across functions
        [ps,ord] = sort(p); m = sum(~isnan(p)); holm = nan(nF,1); rk=0;
        for r = 1:nF
            if isnan(ps(r)), continue; end
            rk=rk+1; holm(ord(r)) = min(1, ps(r)*(m-rk+1));
        end
        sigwin = find(win & holm<0.05);
        fprintf('\n=== %s vs %s (D=%d) ===\n', tests{ti,1}, tests{ti,2}, dim);
        fprintf('%s better (median) on %d/%d functions; Holm-significant wins: %d\n', ...
                tests{ti,1}, sum(win), nF, numel(sigwin));
        if ~isempty(sigwin)
            fprintf('  significant-win functions (F, p_holm, x-better):\n');
            for j = sigwin'
                fprintf('    F%02d  p=%.3g  %.2fx\n', funcs(j), holm(j), ratio(j));
            end
        end
        % also list the biggest median improvements regardless of significance
        [~,so] = sort(ratio,'descend');
        fprintf('  top-3 largest median improvement for %s:\n', tests{ti,1});
        for j = so(1:3)'
            tag = 'ns'; if ~isnan(holm(j))&&holm(j)<0.05, tag='*'; end
            fprintf('    F%02d  %.2fx  p_holm=%.3g %s\n', funcs(j), ratio(j), holm(j), tag);
        end
    end
end
