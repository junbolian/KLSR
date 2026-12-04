function S32_archive_dispersion(dim, nSeed)
% R1 round-2 point 2(c): does the composition of the picked local design -- its
% clustering/spread and its distance to the fit center -- affect the surrogate
% gradient accuracy? At each real fit we log the median pairwise distance of the
% picked points, their mean distance to the fit center (the global best), the
% generation t (a proxy for how converged the archive is), and the RFF direction
% cosine. We then report how |cos| relates to these quantities.
%
% Output: results_ablation/archive_dispersion_D<dim>.mat + printed summary.

    if nargin<1||isempty(dim),   dim=30; end
    if nargin<2||isempty(nSeed), nSeed=5; end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; funcs=1:30; funcs(funcs==2)=[]; MaxIt=floor(10000*dim/N);
    rng(20260127); seeds=randi(2^31-1,nSeed,1);
    fit=struct('D',128,'sigma',1.0,'lambda',1e-3,'k',min(3*dim,200),'df',inf,'quality_min',-Inf,'keep_design',true);

    global KLSR_DISPLOG; %#ok<GVMIS>
    all=zeros(0,7);  % [func t mpd dc cos R2 |gT|]
    fprintf('=== R1.2c archive dispersion vs grad accuracy | D=%d | %d seeds ===\n',dim,nSeed);
    for F=funcs
        [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim); if isempty(dt)||dt~=dim, dt=dim; end
        for s=1:nSeed
            KLSR_DISPLOG=[]; rng(seeds(s),'twister');
            k=struct('tau',25,'p0',0.30,'p1',0.10,'max_evals',2,'variant','klsr', ...
                     'grad_diag',true,'disp_diag',true,'fit',fit);
            try CSO_KLSR(N,MaxIt,lb,ub,dt,fobj,k);
            catch ME, fprintf('  F%02d s%d: %s\n',F,s,ME.message); end
            if ~isempty(KLSR_DISPLOG)
                m=size(KLSR_DISPLOG,1);
                all=[all; [F*ones(m,1), KLSR_DISPLOG]]; %#ok<AGROW>
            end
        end
        fprintf('  F%02d done (%d fits)\n',F,size(all,1));
    end
    save(fullfile(outDir,sprintf('archive_dispersion_D%d.mat',dim)),'all','dim');

    if isempty(all), fprintf('No fits.\n'); return; end
    t=all(:,2); mpd=all(:,3); dc=all(:,4); ac=abs(all(:,5));
    fprintf('\n-- overall (%d fits) --\n', size(all,1));
    fprintf('Spearman(|cos|, pairwise-dispersion) = %.3f\n', corr(mpd,ac,'type','Spearman'));
    fprintf('Spearman(|cos|, dist-to-center)      = %.3f\n', corr(dc,ac,'type','Spearman'));
    fprintf('Spearman(|cos|, generation t)        = %.3f\n', corr(t,ac,'type','Spearman'));
    % quartile bins of dispersion
    q=quantile(mpd,[.25 .5 .75]); edges=[-inf q inf];
    fprintf('\n|cos| by picked-design dispersion quartile (low->high spread):\n');
    for b=1:4
        m=mpd>edges(b)&mpd<=edges(b+1);
        fprintf('  Q%d (n=%5d): median|cos|=%.3f  median dist-to-center=%.3f\n', b, sum(m), median(ac(m)), median(dc(m)));
    end
    fprintf('random |cos| ~= %.3f\nSaved: results_ablation/archive_dispersion_D%d.mat\n', sqrt(2/(pi*dim)), dim);
end
