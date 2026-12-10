function out = extractBefore(str, pat)
  if iscell(str)
    out = cellfun(@(s) extractBefore(s, pat), str, 'UniformOutput', false);
    return;
  end
  if isnumeric(pat)
    out = str(1:min(pat-1, length(str)));
    return;
  end
  idx = strfind(str, pat);
  if isempty(idx)
    out = str;
  else
    out = str(1:idx(1)-1);
  end
end
