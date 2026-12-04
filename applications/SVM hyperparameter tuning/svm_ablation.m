function svm_ablation(dataset)
% Geometry ablation on the 2D SVM hyperparameter-tuning objective (log2C, log2gamma).
% Uses the fixed, variant-enabled CSO_KLSR from the main repo (D:\paper\KLSR),
% with the surrogate DELIBERATELY ENABLED within the 30-iter budget (low warmup/
% stall) so the geometry can actually fire (as shipped, warmup=100>MaxIt=30 => never).
% Compares, under identical budget/trigger/acceptance, only the reflection proposal:
%   anchor / klsr_pure(geometry only) / rand_reflect / rand_perturb / klsr(full) / CSO_base
% Reports validation error (the optimizer's objective) per variant + Wilcoxon.
    if nargin<1||isempty(dataset), dataset='pima'; end
    addpath('D:\paper\KLSR');   % fixed CSO / CSO_KLSR / KLSR / KLSR_fitModel (top of path)

    DATADIR = 'D:\paper\KLSR\KLSR_applications_1dcab82\KLSR_applications_1dcab82\SVM hyperparameter tuning\data';
    fpath = fullfile(DATADIR,'pima-indians-diabetes.csv');
    [X_all,y_all] = load_pima_strict(fpath);

    N=30; Max_iter=30; runs=10; test_ratio=0.50; val_in_train=0.25; seed0=42;
    lb=[-5 -5]; ub=[5 5]; dim=2;

    variants = {'CSO_base','anchor','rand_reflect','rand_perturb','klsr_pure','klsr'};
    nV=numel(variants);
    valerr = nan(runs,nV);

    % geometry ENABLED + relaxed quality gate so the surrogate is actually used
    fitcfg = struct('D',64,'sigma',1.0,'lambda',1e-3,'k',30,'df',inf,'quality_min',0);

    for r=1:runs
        rng(seed0+r,'twister');
        n=size(X_all,1); idx=randperm(n); n_test=max(1,min(n-1,round(test_ratio*n)));
        te=idx(1:n_test); tr=idx(n_test+1:end);
        Xtrf=X_all(tr,:); ytrf=y_all(tr); %#ok<NASGU>
        [Xtrf,~]=fill_nan_by_train_median(X_all(tr,:),X_all(te,:));
        ntr=size(Xtrf,1); i2=randperm(ntr); nv=max(1,min(ntr-1,round(val_in_train*ntr)));
        vi=i2(1:nv); ti=i2(nv+1:end);
        Xtr=Xtrf(ti,:); ytr=ytrf(ti); Xval=Xtrf(vi,:); yval=ytrf(vi);
        fobj=@(x) svm_val_error(x,Xtr,ytr,Xval,yval);

        for v=1:nV
            rng(seed0+r+777*v,'twister');
            vn=variants{v};
            if strcmp(vn,'CSO_base')
                be = CSO(N,Max_iter,lb,ub,dim,fobj);
            else
                k=struct('variant',vn,'tau',3,'p0',0.6,'p1',0.6,'stall_T',1, ...
                         'warmup',2,'stallG',2,'max_evals',2,'qmin',0,'fit',fitcfg);
                be = CSO_KLSR(N,Max_iter,lb,ub,dim,fobj,k);
            end
            valerr(r,v)=be;
        end
        fprintf('run %2d: ',r); for v=1:nV, fprintf('%s=%.4f ',variants{v},valerr(r,v)); end; fprintf('\n');
    end

    fprintf('\n=== SVM (%s) 2D val-error, %d runs ===\n', dataset, runs);
    med=median(valerr,1,'omitnan'); mu=mean(valerr,1,'omitnan');
    for v=1:nV, fprintf('  %-13s median=%.4f mean=%.4f\n',variants{v},med(v),mu(v)); end
    id=containers.Map(variants,num2cell(1:nV));
    kp=valerr(:,id('klsr_pure')); an=valerr(:,id('anchor')); rr=valerr(:,id('rand_reflect'));
    fprintf('\nklsr_pure vs anchor      : geo better on %d/%d runs, signrank p=%.4g\n', sum(kp<an),runs,signrank(kp,an));
    fprintf('klsr_pure vs rand_reflect: geo better on %d/%d runs, signrank p=%.4g\n', sum(kp<rr),runs,signrank(kp,rr));
end

% ---------- helpers (copied from svm_pima_main.m) ----------
function err = svm_val_error(x,X_tr,y_tr,X_val,y_val)
    if numel(unique(y_tr))<2, err=1.0; return; end
    C=2.^x(1); G=2.^x(2); sigma=1/sqrt(2*G);
    [Z_tr,mu,sig]=zscore(X_tr); sig(sig==0)=1; Z_val=(X_val-mu)./sig;
    try
        mdl=fitcsvm(Z_tr,y_tr,'KernelFunction','rbf','KernelScale',sigma,'BoxConstraint',C,'Standardize',false);
        yhat=predict(mdl,Z_val); err=1-mean(double(yhat==y_val));
    catch, err=1.0; end
end

function [Xtr,Xte]=fill_nan_by_train_median(Xtr,Xte)
    for k=1:size(Xtr,2)
        col=Xtr(:,k);
        if any(isnan(col))
            medv=median(col(~isnan(col))); if isempty(medv)||isnan(medv), medv=0; end
            col(isnan(col))=medv; Xtr(:,k)=col;
            c2=Xte(:,k); c2(isnan(c2))=medv; Xte(:,k)=c2;
        end
    end
end

function [X,y]=load_pima_strict(fpath)
    T=readtable(fpath,'PreserveVariableNames',true);
    y=double(T.Outcome(:)); T.Outcome=[];
    vn=string(T.Properties.VariableNames); X=double(table2array(T));
    zm=["Glucose","BloodPressure","SkinThickness","Insulin","BMI"];
    for i=1:numel(zm), j=find(vn==zm(i),1); if ~isempty(j), c=X(:,j); c(c==0)=NaN; X(:,j)=c; end; end
end
