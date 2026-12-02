"""Restore synthetic benchmark evidence; verify archive hash before extraction."""
from pathlib import Path
import hashlib, zipfile
ROOT=Path(__file__).resolve().parent
archive=ROOT/'evidence'/'v5_raw_evidence.zip'
expected='9d2756d55e87fd7acfef36db8fb78bd3753711848b6bc4b7728e4cbd3f8b3e6b'
if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected:
    raise RuntimeError('Evidence archive SHA256 mismatch')
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        target=(ROOT/name).resolve()
        if ROOT not in target.parents:
            raise RuntimeError('Unsafe archive path')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=z.read(name):
            raise RuntimeError(f'Refusing to overwrite modified evidence: {name}')
        target.write_bytes(z.read(name))
print('Restored',len(z.namelist()),'synthetic evidence files')
