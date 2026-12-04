function S33_r2_vs_cos()
% R1 round-2 point 2(b): does higher in-sample surrogate R^2 predict a better
% gradient DIRECTION (|cos|) under the operator's own fit conditions? Uses the
% already-saved grad_accuracy_D{10,30,50}.mat (cols [func R2 cos |gTrue|]).
% Bins |cos| by R^2 (quartiles + the operator's R^2>=0.6 gate) and reports the
% rank correlation and the random-direction baseline. No new simulation.

    outDir=fullfile(pwd,'results_ablation');
    dims=[10 30 50];
    fprintf('=== R1.2b  in-sample R^2  vs  gradient-direction |cos| ===\n');
    for d=dims
        f=fullfile(outDir,sprintf('grad_accuracy_D%d.mat',d));
        if ~exist(f,'file'), fprintf('D=%d: missing %s\n',d,f); continue; end
        S=load(f); A=S.all; R2=A(:,2); ac=abs(A(:,3)); n=size(A,1);
        rnd=sqrt(2/(pi*d));
        fprintf('\n---- D=%d  (%d fits, random |cos|=%.3f) ----\n', d, n, rnd);
        fprintf('Spearman(R^2, |cos|) = %.3f   Pearson = %.3f\n', ...
                corr(R2,ac,'type','Spearman'), corr(R2,ac));
        % R^2 quartile bins
        q=quantile(R2,[.25 .5 .75]); edges=[-inf q inf];
        fprintf('|cos| by in-sample R^2 quartile (low->high fit quality):\n');
        for b=1:4
            m=R2>edges(b)&R2<=edges(b+1);
            fprintf('  Q%d R2(%6.2f,%6.2f] n=%5d : median|cos|=%.3f  frac>random=%.2f\n', ...
                b, edges(b), edges(b+1), sum(m), median(ac(m)), mean(ac(m)>rnd));
        end
        % the operator's own gate
        for thr=[0.6 0.8 0.9]
            hi=R2>=thr;
            if any(hi)
                fprintf('  R2>=%.1f (%4.1f%% of fits): median|cos|=%.3f  (random=%.3f)\n', ...
                    thr, 100*mean(hi), median(ac(hi)), rnd);
            else
                fprintf('  R2>=%.1f : no fits\n', thr);
            end
        end
    end
    fprintf('\nInterpretation: if |cos| stays ~random even in the top R^2 bin, in-sample\nfit quality does NOT buy directional accuracy under operator conditions.\n');
end
