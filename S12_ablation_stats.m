function S12_ablation_stats(dim)
% Statistics for the KLSR geometry ablation: mean rank + Wilcoxon signed-rank
% (across functions, on per-function medians) with Holm correction.
    if nargin < 1 || isempty(dim), dim = 30; end
    L = load(fullfile('results_ablation', sprintf('raw_ABLATION_CSO_D%d.mat', dim)));
    best = L.best; variants = cellfun(@char, L.meta.variants, 'uni', 0);
    med = median(best, 3, 'omitnan');          % nF x V
    [nF, V] = size(med);

    % mean rank
    ranks = zeros(nF, V);
    for f = 1:nF
        [~, ord] = sort(med(f,:), 'ascend');
        rr = zeros(1,V); rr(ord) = 1:V; ranks(f,:) = rr;
    end
    meanRank = mean(ranks, 1);
    fprintf('=== mean rank (1=best), %d functions, D=%d ===\n', nF, dim);
    [sr, so] = sort(meanRank);
    for j = 1:V, fprintf('  %-13s %.2f\n', variants{so(j)}, sr(j)); end

    % pairwise Wilcoxon signed-rank on paired per-function medians
    idx = containers.Map(variants, num2cell(1:V));
    pairs = {'klsr','anchor'; 'klsr','rand_perturb'; 'klsr','klsr_pure'; ...
             'klsr','CSO_base'; 'anchor','CSO_base'; 'klsr_pure','CSO_base'; ...
             'anchor','rand_perturb'};
    np = size(pairs,1); praw = nan(np,1); wins = zeros(np,1); dirn = zeros(np,1);
    hasSR = exist('signrank','file');
    for i = 1:np
        a = idx(pairs{i,1}); b = idx(pairs{i,2});
        da = med(:,a); db = med(:,b);
        wins(i) = sum(da < db);
        dirn(i) = sign(median(da - db));
        if hasSR, praw(i) = signrank(da, db); end
    end
    % Holm
    [ps, ord] = sort(praw); holm = nan(np,1);
    for r = 1:np, holm(ord(r)) = min(1, ps(r) * (np - r + 1)); end

    fprintf('\n=== pairwise Wilcoxon signed-rank (on per-function medians) ===\n');
    fprintf('%-25s %-9s %-11s %-11s %-4s\n','A vs B','A<B(/29)','p_raw','p_holm','dir');
    for i = 1:np
        star = '';
        if ~isnan(holm(i)) && holm(i) < 0.05, star = '*'; end
        ds = '=';
        if dirn(i) < 0, ds = 'A<B'; elseif dirn(i) > 0, ds = 'A>B'; end
        fprintf('%-11s vs %-10s %2d/%-6d %-11.4g %-11.4g %s%s\n', ...
                pairs{i,1}, pairs{i,2}, wins(i), nF, praw(i), holm(i), ds, star);
    end
    fprintf('\n(dir: A<B means A has smaller/better median; * = Holm-significant at 0.05)\n');
end
