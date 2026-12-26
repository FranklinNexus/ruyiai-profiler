"""Import pinned mm, real FlagGems runtime/libtuner, omit top-level eager registration of unrelated operators."""
import os,sys,types,importlib,importlib.machinery,hashlib
from pathlib import Path
pin='b547a41ee162a3d83ac22c8459596c4f9acba5b6'
src=Path(os.environ.get('FLAG_SRC',str(Path.cwd()/('FlagGems-'+pin)/'src')))/'flag_gems'
def namespace(name,loc):
    mod=types.ModuleType(name);mod.__path__=[str(loc)];mod.__package__=name;mod.__file__=str(loc/'__init__.py')
    mod.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True)
    mod.__spec__.submodule_search_locations=mod.__path__;sys.modules[name]=mod;return mod
def load():
    namespace('flag_gems',src)
    from flag_gems import runtime
    assert runtime.device.vendor_name=='spacemit'
    pkg=src/'runtime/backend/_spacemit'
    namespace('_spacemit.ops',pkg/'ops')
    mm=importlib.import_module('_spacemit.ops.mm');assert hashlib.sha256(Path(mm.__file__).read_bytes()).hexdigest()=='82f4d3226661245ef704b00de046585539c6af52e7f74090620e7ccfb62d6f70'
    return mm
if __name__=='__main__':
    load()
    import runpy
    runpy.run_path('run_mm.py',run_name='__main__')
