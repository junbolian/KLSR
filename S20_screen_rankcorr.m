function S20_screen_rankcorr()
% Feasibility gate for surrogate-assisted SCREENING: can a global RFF-KRR surrogate
% RANK offspring (Spearman corr between predicted and true fitness), even where its
% R^2 is poor? Screening only needs rank, not gradient or accurate values.
%
% For each function: run a minimal DE to build a realistic evaluated archive; at
% several snapshots fit the surrogate on the archive (median-heuristic bandwidth),
% generate a fresh batch of DE offspring from the current population, truly evaluate
% them, and report Spearman(pred, true) and R^2 on that held-out batch.

    Fs = [1 5 7 10 14 16 21 24 30];
    dim = 30; N = 50; gens = 200; Kq = 200;
    snaps = round([0.25 0.5 0.75 1.0]*gens);
    Dfeat = 256; lambda = 1e-3;

    rng(20260927);
    fprintf('=== screening feasibility: Spearman(pred,true) of offspring | D=%d ===\n', dim);
    fprintf('%-5s %-10s %-10s %-10s %-10s\n','F','snap','medSpear','medR2','n');
    allS = []; allR = [];
    for F = Fs
        [lb,ub,dt,fobj] = Get_Functions_cec2017(F,dim);
        lb=lb(:)'; ub=ub(:)'; rngv=max(ub-lb,eps);
        X = repmat(lb,N,1)+rand(N,dim).*repmat(ub-lb,N,1);
        Fv = arrayfun(@(i) fobj(X(i,:)), (1:N)');
        AX = X; AF = Fv;
        for g = 1:gens
            % simple DE/rand/1/bin step
            Xn = X;
            for i=1:N
                r=randperm(N,3); v=X(r(1),:)+0.5*(X(r(2),:)-X(r(3),:));
                v=min(max(v,lb),ub);
                cr=rand(1,dim)<0.9; if ~any(cr), cr(randi(dim))=true; end
                u=X(i,:); u(cr)=v(cr);
                fu=fobj(u);
                if fu<Fv(i), Xn(i,:)=u; Fv(i)=fu; end
                AX(end+1,:)=u; AF(end+1)=fu; %#ok<AGROW>
            end
            X=Xn;
            if ismember(g,snaps)
                % fit on up to 500 most-recent archive points
                m=size(AX,1); sel=max(1,m-499):m; TX=AX(sel,:); TF=AF(sel);
                model=fit_rff(TX,TF,lb,ub,Dfeat,lambda);
                % fresh offspring batch from current population
                Q=zeros(Kq,dim);
                for q=1:Kq
                    r=randperm(N,3); v=X(r(1),:)+0.5*(X(r(2),:)-X(r(3),:));
                    Q(q,:)=min(max(v,lb),ub);
                end
                QT=arrayfun(@(q) fobj(Q(q,:)), (1:Kq)');
                QP=predict_rff(model,Q,lb,ub);
                ok=isfinite(QT)&isfinite(QP);
                sp=corr(QP(ok),QT(ok),'type','Spearman');
                ss_res=sum((QT(ok)-QP(ok)).^2); ss_tot=sum((QT(ok)-mean(QT(ok))).^2)+eps;
                r2=1-ss_res/ss_tot;
                fprintf('F%-4d %-10d %-10.3f %-10.3f %-10d\n',F,g,sp,r2,nnz(ok));
                allS(end+1)=sp; allR(end+1)=r2; %#ok<AGROW>
            end
        end
    end
    fprintf('\n== OVERALL: median Spearman = %.3f | median R2 = %.3f | frac Spearman>0.5 = %.2f ==\n', ...
        median(allS), median(allR), mean(allS>0.5));
    fprintf('(Spearman near 1 => surrogate ranks offspring well => screening viable; near 0 => doomed)\n');
end

function model = fit_rff(X,F,lb,ub,D,lambda)
    d=size(X,2); rngv=max(ub-lb,eps); S=(X-lb)./rngv;
    % median-heuristic bandwidth in standardized space
    ns=min(size(S,1),200); idx=randperm(size(S,1),ns); Ss=S(idx,:);
    Dm=pdist(Ss); sigma=median(Dm(Dm>0)); if isempty(sigma)||sigma<=0, sigma=1; end
    Omega=randn(d,D)/sigma; b=2*pi*rand(1,D);
    Phi=sqrt(2/D)*cos(S*Omega+b);
    w=(Phi.'*Phi+lambda*eye(D))\(Phi.'*F(:));
    model=struct('Omega',Omega,'b',b,'w',w,'D',D,'lb',lb,'ub',ub);
end

function p = predict_rff(model,Xq,lb,ub)
    rngv=max(ub-lb,eps); Sq=(Xq-lb)./rngv;
    Phi=sqrt(2/model.D)*cos(Sq*model.Omega+model.b);
    p=Phi*model.w;
end
