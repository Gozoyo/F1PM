"""Write guard: any write outside this folder raises."""
import builtins, os, pathlib, io
HERE = pathlib.Path(__file__).resolve().parent
def _ok(p):
    try: return pathlib.Path(p).resolve().is_relative_to(HERE)
    except Exception: return False
_open = builtins.open
def gopen(f, mode='r', *a, **k):
    if any(m in mode for m in 'wax+') and not isinstance(f, int) and not _ok(f): raise PermissionError(f'WRITE GUARD: {f}')
    return _open(f, mode, *a, **k)
builtins.open = gopen; io.open = gopen
_rep = os.replace
def grep_(a, b, *x, **k):
    if not _ok(b): raise PermissionError(f'WRITE GUARD: {b}')
    return _rep(a, b, *x, **k)
os.replace = grep_
for nm in ('mkdir',):
    _m = getattr(pathlib.Path, nm)
    def gm(self, *a, _m=_m, **k):
        if not _ok(self) and not self.exists(): raise PermissionError(f'WRITE GUARD: {self}')
        return _m(self, *a, **k)
    setattr(pathlib.Path, nm, gm)
