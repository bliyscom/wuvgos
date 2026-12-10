function tf = contains(str, pat, varargin)
  if iscell(str)
    tf = cellfun(@(s) contains(s, pat, varargin{:}), str);
    return;
  end
  if iscell(pat)
    tf = any(cellfun(@(p) contains(str, p, varargin{:}), pat));
    return;
  end
  tf = ~isempty(strfind(str, pat));
end
