pkg load netcdf; pkg load statistics; pkg load io;
hhi_vec = [0.0139, 0.0051, 0.1664, 0.0406, 0.0261, 0.9500, 0.9500, 0.9500, 0.9500, 0.0472, 0.1338];
alphas = [0.0, 2.5, 10.0, 50.0, 100.0];
base_xyz = [];
for k = 1:length(alphas)
  a = alphas(k);
  load('guiparameter.mat');
  parameter.hhi_alpha = a;
  parameter.hhi_vec = hhi_vec;
  parameter.lsmopt.ascii_snx = 0;
  save('guiparameter.mat', 'parameter');
  load('../DATA/LEVEL1/2024/20240117-vo4017_parameter.mat');
  parameter.hhi_alpha = a;
  parameter.hhi_vec = hhi_vec;
  parameter.lsmopt.ascii_snx = 0;
  save('../DATA/LEVEL1/2024/20240117-vo4017_parameter.mat', 'parameter');
  try
    vievs('BATCH');
  catch err
    fprintf('Note (post-save): %s\n', err.message);
  end
  load('../DATA/LEVEL3/2024/res_20240117-vo4017.mat');
  load('../DATA/LEVEL3/2024/x_20240117-vo4017.mat');
  wrms_ps = rms(res.mainVal) / 0.0299792458;
  xyz = [[x_.coorx.val]; [x_.coory.val]; [x_.coorz.val]]'; % 11x3 in cm
  hob_norm_cm = norm(xyz(2,:));
  if k == 1
    base_xyz = xyz;
    max_d_mm = 0.0;
  else
    max_d_mm = max(sqrt(sum((xyz - base_xyz).^2, 2))) * 10.0;
  end
  fprintf('SWEEP_RESULT: alpha=%.1f ps^2 | WRMS=%.3f ps | HOBART12_3D=%.4f cm | MaxCoordShift=%.4f mm\n', a, wrms_ps, hob_norm_cm, max_d_mm);
end
