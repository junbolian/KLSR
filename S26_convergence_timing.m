function S26_convergence_timing(dim, R)
% T5 (R3.8, second half): median convergence curves PLUS the timing of successful
% KLSR interventions. For the deployed CSO-KLSR run we log every accepted injected
% reflection (evaluation index + whether a mirror/surrogate or an anchor/opposition
% candidate won) and draw them as a rug under each convergence panel.
% Curves: baseline CSO, opposition reflection (CSO_MECH anchor), deployed CSO-KLSR.
% Uses the deployed calibration (tau=50). Saves data first (crash-safe), then the figure.
    if nargin<1||isempty(dim), dim=30; end
    if nargin<2||isempty(R),   R=10;  end
    if ~exist('figures','dir'), mkdir('figures'); end
    outDir=fullfile(pwd,'results_ablation'); if ~exist(outDir,'dir'), mkdir(outDir); end
    N=100; MaxIt=floor(10000*dim/N); Fs=[1 5 10 14 21 30];
    kopt=struct('tau',50,'p0',0.30,'p1',0.10,'max_evals',2);
    rng(20260927); seeds=randi(2^31-1,R,1);

    curves=struct(); acclog=struct();
    for gi=1:numel(Fs)
        F=Fs(gi); [lb,ub,dt,fobj]=Get_Functions_cec2017(F,dim);
        Cb=nan(R,MaxIt); Ck=nan(R,MaxIt); Ca=nan(R,MaxIt); AL=zeros(0,2);
        for r=1:R
            rng(seeds(r),'twister'); [~,~,cb]      =CSO(N,MaxIt,lb,ub,dt,fobj);                         Cb(r,1:numel(cb))=cb;
            rng(seeds(r),'twister'); [~,~,ck,al]   =CSO_KLSR(N,MaxIt,lb,ub,dt,fobj,kopt);               Ck(r,1:numel(ck))=ck; AL=[AL; al]; %#ok<AGROW>
            rng(seeds(r),'twister'); [~,~,ca]      =CSO_MECH(N,MaxIt,lb,ub,dt,fobj,struct('mech','anchor')); Ca(r,1:numel(ca))=ca;
        end
        x=(1:MaxIt)*N;
        curves.(sprintf('F%02d',F))=struct('evals',x,'base',median(Cb,1,'omitnan'),'klsr',median(Ck,1,'omitnan'),'anchor',median(Ca,1,'omitnan'));
        acclog.(sprintf('F%02d',F))=AL;
        save(fullfile(outDir,'convergence_timing.mat'),'curves','acclog','Fs','dim','R');
        fprintf('F%02d: %d accepted injections (mirror %d, anchor %d)\n', F, size(AL,1), sum(AL(:,2)==1), sum(AL(:,2)==2));
    end

    try
        fig=figure('Color','w','Position',[100 100 1180 680],'Visible','off');
        for gi=1:numel(Fs)
            c=curves.(sprintf('F%02d',Fs(gi))); AL=acclog.(sprintf('F%02d',Fs(gi)));
            ax=subplot(2,3,gi);
            semilogy(c.evals,c.base,'-','LineWidth',1.4,'Color',[0.4 0.4 0.4]); hold on;
            semilogy(c.evals,c.anchor,'-','LineWidth',1.4,'Color',[0 0.45 0.74]);
            semilogy(c.evals,c.klsr,'-','LineWidth',1.4,'Color',[0.85 0.10 0.10]);
            grid on; yl=ylim; lo=log10(yl(1)); hi=log10(yl(2));
            ya=10^(lo+0.06*(hi-lo)); ym=10^(lo+0.02*(hi-lo));
            anc=AL(AL(:,2)==2,1); mir=AL(AL(:,2)==1,1);
            if ~isempty(anc), plot(anc, ya*ones(size(anc)), '|','Color',[0 0.45 0.74],'MarkerSize',5,'LineWidth',0.5); end
            if ~isempty(mir), plot(mir, ym*ones(size(mir)), '|','Color',[0.85 0.10 0.10],'MarkerSize',7,'LineWidth',0.9); end
            set(ax,'Color','w','XColor','k','YColor','k','GridColor',[0.8 0.8 0.8],'FontSize',10,'LineWidth',0.8);
            title(sprintf('F%02d',Fs(gi)),'Color','k','FontWeight','bold');
            xlabel('evaluations','Color','k'); ylabel('best-so-far','Color','k');
            if gi==1
                hb=plot(nan,nan,'-','Color',[0.4 0.4 0.4],'LineWidth',1.4);
                ho=plot(nan,nan,'-','Color',[0 0.45 0.74],'LineWidth',1.4);
                hk=plot(nan,nan,'-','Color',[0.85 0.10 0.10],'LineWidth',1.4);
                ha=plot(nan,nan,'|','Color',[0 0.45 0.74],'MarkerSize',5,'LineWidth',0.5);
                hm=plot(nan,nan,'|','Color',[0.85 0.10 0.10],'MarkerSize',7,'LineWidth',0.9);
                lg=legend([hb ho hk ha hm],{'CSO','opposition','CSO-KLSR','anchor accept','mirror accept'},'Location','northeast','FontSize',7,'TextColor','k');
                set(lg,'Color','w','EdgeColor',[0.6 0.6 0.6]);
            end
        end
        set(fig,'InvertHardcopy','off');
        try, exportgraphics(fig,fullfile('figures','Fig_convergence.pdf'),'ContentType','vector','BackgroundColor','white');
        catch, print(fig,fullfile('figures','Fig_convergence'),'-dpdf','-bestfit'); end
        close(fig); fprintf('figure written: figures/Fig_convergence.pdf\n');
    catch ME
        fprintf('figure step failed (%s); data saved.\n', ME.message);
    end

    allAL=zeros(0,2); for gi=1:numel(Fs), allAL=[allAL; acclog.(sprintf('F%02d',Fs(gi)))]; end %#ok<AGROW>
    if ~isempty(allAL)
        fprintf('\n== overall: %d accepted injections | mirror %d (%.1f%%), anchor %d (%.1f%%) ==\n', ...
            size(allAL,1), sum(allAL(:,2)==1), 100*mean(allAL(:,2)==1), sum(allAL(:,2)==2), 100*mean(allAL(:,2)==2));
    end
end
