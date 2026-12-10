function files = untar(tarfile, outputdir)
  if nargin < 2 || isempty(outputdir)
    outputdir = '.';
  end
  if ~exist(outputdir, 'dir')
    mkdir(outputdir);
  end
  cmd = sprintf('tar -xzf "%s" -C "%s"', tarfile, outputdir);
  [status, out] = system(cmd);
  if status ~= 0
    error('untar failed: %s', out);
  end
  files = {};
end
