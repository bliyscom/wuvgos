function out = split(str, pat)
  if nargin < 2
    pat = ' ';
  end
  if iscell(str) && numel(str) == 1
    str = str{1};
  end
  if iscell(str)
    out = cellfun(@(s) split(s, pat), str, 'UniformOutput', false);
    return;
  end
  out = strsplit(strtrim(str), pat);
end
