"""Re-use the checked Windows runtime and the user's visual assets from v1."""
import argparse,io,zipfile,hashlib
from pathlib import Path
import numpy as np
from ground import HERE

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('v1',type=Path);p.add_argument('dest',type=Path)
    args=p.parse_args()
    assert not args.dest.exists()
    top='M545-Blind-v2/'
    with zipfile.ZipFile(args.v1) as old,zipfile.ZipFile(args.dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as new:
        for n in old.namelist():
            tail=n.partition('/')[2]
            if tail.startswith(('runtime/','m545_visual/')):new.writestr(top+tail,old.read(n))
        for pattern in ('*.py','*.npy','*.npz','*.xml','*.png','*.html','run/*.json','run/*.jsonl','run/*.txt','run/*.npz','run/*.npy'):
            for f in sorted(HERE.glob(pattern)):
                if f.name!='package_win.py':new.write(f,top+'m545_drive/'+f.relative_to(HERE).as_posix())
        new.write(HERE/'使用说明.txt',top+'使用说明.txt')
        cmd='@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\nset OPENBLAS_NUM_THREADS=1\r\nset PYOPENGL_PLATFORM=\r\nset MUJOCO_GL=glfw\r\n"runtime\\python.exe" -B "m545_drive\\server.py" --port 8877 --open-browser\r\nif errorlevel 1 pause\r\n'
        new.writestr(top+'Start-local.cmd',cmd.encode('ascii'))
    with zipfile.ZipFile(args.dest) as z:
        assert z.testzip() is None
        assert z.read(top+'m545_drive/blind.npz')==(HERE/'blind.npz').read_bytes()
        assert b'../m545_drive' in z.read(top+'runtime/python313._pth')
        for n in ['m545_visual/m545.urdf','m545_drive/index.html','m545_drive/run/test.json','runtime/python.exe']:
            assert top+n in z.namelist()
    print(args.dest,args.dest.stat().st_size,hashlib.sha256(args.dest.read_bytes()).hexdigest())
    patch=args.dest.with_name('M545-Blind-v2-Update.zip')
    with zipfile.ZipFile(args.dest) as full,zipfile.ZipFile(patch,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as update:
        for n in full.namelist():
            if n.startswith(top+'m545_visual/meshes/') and n.endswith('_WHEEL.dae'):
                update.writestr('m545_v2/wheel_visual/'+Path(n).name,full.read(n))
            if n.startswith(top+'m545_drive/'):
                update.writestr(n.replace(top+'m545_drive/','m545_v2/',1),full.read(n))
        update.writestr('m545_v2/使用说明.txt',full.read(top+'使用说明.txt'))
        start=full.read(top+'Start-local.cmd').decode('ascii').splitlines()
        cmd_pos=next(i for i,line in enumerate(start) if line.startswith('"runtime'))
        start[cmd_pos:cmd_pos+1]=[
            'if not exist "runtime\\python.exe" (echo Extract this update beside the old Start-local.cmd, then retry. & pause & exit /b 1)',
            '''"runtime\\python.exe" -B -c "import sys,runpy; sys.path.insert(0,'m545_v2'); sys.argv=['m545_v2/server.py','--port','8877','--open-browser']; runpy.run_path(sys.argv[0],run_name='__main__')"'''
        ]
        update.writestr('Start-v2.cmd',('\r\n'.join(start)+'\r\n').encode('ascii'))
    with zipfile.ZipFile(patch) as z:
        assert z.testzip() is None and z.read('m545_v2/blind.npz')==(HERE/'blind.npz').read_bytes()
        assert not any(n.startswith(('runtime/','m545_drive/','m545_visual/')) for n in z.namelist())
    print(patch,patch.stat().st_size,hashlib.sha256(patch.read_bytes()).hexdigest())
