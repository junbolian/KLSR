function run_cross_diag()
% Round-2 R1.2d runner: cross-surrogate diagnostic in both regimes, all dims.
  dims = [30 10 50];
  for d = dims
    fprintf('\n########## S27 IDEAL (well-placed) d=%d ##########\n', d); drawnow;
    try S27_cross_surrogate(d, 40); catch ME, fprintf('S27 d=%d ERR: %s\n', d, ME.message); end
    fprintf('\n########## S28 REAL (operator conditions) d=%d ##########\n', d); drawnow;
    try S28_cross_surrogate_real(d, 5); catch ME, fprintf('S28 d=%d ERR: %s\n', d, ME.message); end
  end
  fprintf('\n########## ALL CROSS-SURROGATE RUNS DONE ##########\n');
end
