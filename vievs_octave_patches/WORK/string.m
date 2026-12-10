function out = string(x)
  if ischar(x)
    out = cellstr(x);
  elseif iscell(x)
    out = x;
  else
    out = num2str(x);
  end
end
