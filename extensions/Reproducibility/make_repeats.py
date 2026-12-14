"""Create two isolated replays with the seed pairs fixed in geometry/REPEAT.md."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile

BASE = Path(__file__).resolve().parent
SRC = BASE / "geometry"


def generate(first):
    out = BASE / f"repeat{first}" / "geometry"
    out.mkdir(parents=True, exist_ok=False)
    lock = json.loads((SRC / "fit_lock.json").read_bytes())
    for name in sorted(set(lock) | {"queue.sh", "REPEAT.md", "sample.py", "score.py",
                                    "polyhedron.py", "analyze.py", "oblique_bounds.py"}):
        data = (SRC / name).read_bytes()
        if name in lock and hashlib.sha256(data).hexdigest() != lock[name]:
            raise ValueError(name)
        if name in {"fit.py", "sample.py"}:
            for old, new in [(12, first), (13, first + 1)]:
                token = f"202612{old}".encode()
                if data.count(token) != 1:
                    raise ValueError(name)
                data = data.replace(token, f"202612{new}".encode())
        (out / name).write_bytes(data)
        if name in lock or name in {"REPEAT.md", "sample.py"}:
            lock[name] = hashlib.sha256(data).hexdigest()
    (out / "fit_lock.json").write_bytes(json.dumps(lock, indent=2).encode())
    (out / "results").mkdir()
    copyfile(SRC / "results/input_audit.json", out / "results/input_audit.json")


if __name__ == "__main__":
    for seed in (14, 16):
        generate(seed)

