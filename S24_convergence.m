function S24_convergence(dim, R)
% R3.8: median convergence curves (best-so-far vs evaluations) for baseline CSO,
% the deployed operator (CSO-KLSR), and pure opposition reflection, on representative
% CEC2017 functions. Saves the curve DATA first (crash-safe), then writes a figure.
    if nargin<1||isempty(dim), dim=30; end
    if nargin<2||isempty(R),   R=10;  end
    if ~exist('figures','dir'), mkdir('figures'); end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; MaxIt=floor(10000*dim/N); Fs=[1 5 10 14 21 30];
    kopt=struct('tau',25,'p0',0.30,'p1',0.10,'max_evals',2);
    rng(20260927); seeds=randi(2^31-1,R,1);

    curves=struct();
    for gi=1:numel(Fs)
        F=Fs(gi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim);
        Cb=nan(R,MaxIt); Ck=nan(R,MaxIt); Ca=nan(R,MaxIt);
        for r=1:R
            rng(seeds(r),'twister'); [~,~,cb]=CSO(N,MaxIt,lb,ub,dt,fobj);           Cb(r,1:numel(cb))=cb;
            rng(seeds(r),'twister'); [~,~,ck]=CSO_KLSR(N,MaxIt,lb,ub,dt,fobj,kopt);  Ck(r,1:numel(ck))=ck;
            rng(seeds(r),'twister'); [~,~,ca]=CSO_MECH(N,MaxIt,lb,ub,dt,fobj,struct('mech','anchor')); Ca(r,1:numel(ca))=ca;
        end
        x=(1:MaxIt)*N;
        curves.(sprintf('F%02d',F))=struct('evals',x, ...
            'base',median(Cb,1,'omitnan'),'klsr',median(Ck,1,'omitnan'),'anchor',median(Ca,1,'omitnan'));
        save(fullfile(outDir,'convergence_curves.mat'),'curves','Fs','dim','R');   % save-first, per function
        fprintf('F%02d curves collected\n',F);
    end

    % ---- figure (best effort; data already saved) ----
    try
        fig=figure('Color','w','Position',[100 100 1100 650],'Visible','off');
        for gi=1:numel(Fs)
            c=curves.(sprintf('F%02d',Fs(gi)));
            ax=subplot(2,3,gi);
            semilogy(c.evals,c.base,'-','LineWidth',1.4,'Color',[0.4 0.4 0.4]); hold on;
            semilogy(c.evals,c.anchor,'-','LineWidth',1.4,'Color',[0 0.45 0.74]);
            semilogy(c.evals,c.klsr,'-','LineWidth',1.4,'Color',[0.85 0.10 0.10]);
            grid on;
            set(ax,'Color','w','XColor','k','YColor','k','GridColor',[0.8 0.8 0.8],'FontSize',10,'LineWidth',0.8);
            title(sprintf('F%02d',Fs(gi)),'Color','k','FontWeight','bold');
            xlabel('evaluations','Color','k'); ylabel('best-so-far','Color','k');
            if gi==1
                lg=legend({'CSO','opposition','CSO-KLSR'},'Location','northeast','FontSize',8,'TextColor','k');
                set(lg,'Color','w','EdgeColor',[0.6 0.6 0.6]);
            end
        end
        set(fig,'InvertHardcopy','off');
        try
            exportgraphics(fig, fullfile('figures','Fig_convergence.pdf'), 'ContentType','vector','BackgroundColor','white');
        catch
            print(fig, fullfile('figures','Fig_convergence'), '-dpdf', '-bestfit');
        end
        close(fig);
        fprintf('figure written: figures/Fig_convergence.pdf\n');
    catch ME
        fprintf('figure step failed (%s); curve data is saved and can be plotted separately.\n', ME.message);
    end
end
