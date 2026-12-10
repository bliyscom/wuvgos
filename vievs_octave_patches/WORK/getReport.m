function msg = getReport(err, varargin)
  msg = [err.message, "\n"];
  if isfield(err, 'stack') && ~isempty(err.stack)
    for k = 1:length(err.stack)
      msg = [msg, sprintf("  in %s at line %d\n", err.stack(k).name, err.stack(k).line)];
    end
  end
end
