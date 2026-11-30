# Usage: python3 -I mk.py <benchmarks/cases/X.toml> <UPF> <out.toml> <amp>  (seed 601, T=1, as scripts/fast_screen.py)
import importlib.util, sys, pathlib
spec = importlib.util.spec_from_file_location("fs", pathlib.Path(__file__).resolve().parents[5] / "scripts" / "fast_screen.py")
fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)
case, upf, out, amp = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
extra = sys.argv[5:]
c = fs.load_case(case)
pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out).write_text(fs.case_input(c, upf, 601, amp, 1, extra))
