function [gbest, gbestx, curve] = DE_SAEA(N, MaxFEs, lb, ub, dim, fobj, opts)
% DE with surrogate-assisted screening under an EXPENSIVE (small-FE) budget.
% opts.mode: 'none' (plain DE), 'always' (always screen), 'gated' (screen only
%            when the surrogate's recent rank-reliability exceeds a threshold).
% Screening: for a target, generate K trial vectors, predict all with the RFF-KRR
% surrogate, and truly evaluate only the top-1 predicted (costs 1 FE, considers K).
% Reliability: rolling Spearman between predicted and true fitness of recently
% evaluated trials (free, since we evaluate them anyway).
    if isscalar(lb), lb=lb*ones(1,dim); end
    if isscalar(ub), ub=ub*ones(1,dim); end
    if nargin<7||isempty(opts), opts=struct; end
    if ~isfield(opts,'mode'),   opts.mode='gated'; end
    if ~isfield(opts,'K'),      opts.K=5;    end       % screening pool size
    if ~isfield(opts,'thresh'), opts.thresh=0.5; end   % Spearman gate
    if ~isfield(opts,'Fw'),     opts.Fw=0.5;  end
    if ~isfield(opts,'CR'),     opts.CR=0.9;  end
    if ~isfield(opts,'refit'),  opts.refit=1; end       % refit every gen
    if ~isfield(opts,'win'),    opts.win=100; end       % reliability window (last-N pairs)
    if ~isfield(opts,'Dfeat'),  opts.Dfeat=256; end

    lb=lb(:)'; ub=ub(:)'; rngv=max(ub-lb,eps);
    X=repmat(lb,N,1)+rand(N,dim).*repmat(ub-lb,N,1);
    F=zeros(N,1); for i=1:N, F(i)=fobj(X(i,:)); end
    nfes=N; [gbest,gi]=min(F); gbestx=X(gi,:);
    AX=X; AF=F;                          % archive (evaluated)
    predlog=[]; truelog=[];              % recent (pred,true) pairs for reliability
    relia=0;                             % current rolling Spearman
    model=[];
    curve=zeros(1,MaxFEs); curve(1:nfes)=gbest;

    g=0;
    while nfes < MaxFEs
        g=g+1;
        if mod(g,opts.refit)==1 || isempty(model)
            m=size(AX,1); sel=max(1,m-499):m;
            model=fit_rff(AX(sel,:),AF(sel),lb,ub,opts.Dfeat,1e-3);
        end
        screen_on = strcmp(opts.mode,'always') || (strcmp(opts.mode,'gated') && relia>opts.thresh);
        for i=1:N
            if nfes>=MaxFEs, break; end
            if screen_on && strcmp(opts.mode,'none')==0
                % generate K trials, predict, evaluate best-predicted only
                T=zeros(opts.K,dim);
                for k=1:opts.K, T(k,:)=mutate(X,F,i,N,dim,lb,ub,opts); end
                P=predict_rff(model,T,lb,ub);
                [~,bk]=min(P); u=T(bk,:); pu=P(bk);
            else
                u=mutate(X,F,i,N,dim,lb,ub,opts);
                pu=predict_rff(model,u,lb,ub);
            end
            fu=fobj(u); nfes=nfes+1;
            AX(end+1,:)=u; AF(end+1)=fu; %#ok<AGROW>
            predlog(end+1)=pu; truelog(end+1)=fu; %#ok<AGROW>
            if fu<F(i), F(i)=fu; X(i,:)=u; if fu<gbest, gbest=fu; gbestx=u; end; end
            if nfes<=numel(curve), curve(nfes)=gbest; end
        end
        % update rolling reliability (Spearman over last window)
        if numel(truelog)>opts.win
            predlog=predlog(end-opts.win+1:end); truelog=truelog(end-opts.win+1:end);
        end
        if numel(truelog)>=20
            r=corr(predlog(:),truelog(:),'type','Spearman'); if isfinite(r), relia=r; end
        end
    end
    if nfes<numel(curve), curve(nfes+1:end)=gbest; end
    curve=curve(1:min(MaxFEs,numel(curve)));
end

function u=mutate(X,F,i,N,dim,lb,ub,opts)
    r=randperm(N,3); v=X(r(1),:)+opts.Fw*(X(r(2),:)-X(r(3),:));
    v=min(max(v,lb),ub);
    cr=rand(1,dim)<opts.CR; if ~any(cr), cr(randi(dim))=true; end
    u=X(i,:); u(cr)=v(cr);
end

function model=fit_rff(X,F,lb,ub,D,lambda)
    d=size(X,2); rngv=max(ub-lb,eps); S=(X-lb)./rngv;
    ns=min(size(S,1),200); idx=randperm(size(S,1),ns); Ss=S(idx,:);
    Dm=pdist(Ss); sigma=median(Dm(Dm>0)); if isempty(sigma)||sigma<=0, sigma=1; end
    Omega=randn(d,D)/sigma; b=2*pi*rand(1,D);
    Phi=sqrt(2/D)*cos(S*Omega+b);
    w=(Phi.'*Phi+lambda*eye(D))\(Phi.'*F(:));
    model=struct('Omega',Omega,'b',b,'w',w,'D',D);
end

function p=predict_rff(model,Xq,lb,ub)
    rngv=max(ub-lb,eps); Sq=(Xq-lb)./rngv;
    Phi=sqrt(2/model.D)*cos(Sq*model.Omega+model.b);
    p=Phi*model.w;
end
