function run_round2_batch()
% Round-2 remaining runs, serial. Each saves incrementally + independent output.
  jobs = { 'S32 archive dispersion (2c)',      @() S32_archive_dispersion(30,5);
           'S31 surrogate sensitivity (5)',    @() S31_surrogate_sensitivity(30,10);
           'S29 order/boundary (4iv,13)',      @() S29_order_boundary(50,30);
           'S30 broad stagnation (7)',         @() S30_stagnation_broad(50,30) };
  for j = 1:size(jobs,1)
    fprintf('\n############### START %s @ %s ###############\n', jobs{j,1}, datestr(now,31)); drawnow;
    try, jobs{j,2}();
    catch ME, fprintf('### %s FAILED: %s\n', jobs{j,1}, getReport(ME)); end
    fprintf('############### DONE  %s @ %s ###############\n', jobs{j,1}, datestr(now,31)); drawnow;
  end
  fprintf('\n############### ALL ROUND-2 BATCH RUNS COMPLETE ###############\n');
end
