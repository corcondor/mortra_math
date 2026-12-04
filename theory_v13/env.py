"""Use the existing V11 circuit compiler and independent ANF checker."""
from pathlib import Path
import runpy
_globals=runpy.run_path(str(Path(__file__).resolve().parent.parent/'theory_v11'/'env.py'))
compile_frames=_globals['compile_frames']
verify_circuit=_globals['verify_circuit']
