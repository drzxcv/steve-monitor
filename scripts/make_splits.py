"""Write configs/splits.json once, before any gameplay is collected. Refuses to overwrite."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steve_monitor.splits import make_pilot_seeds, make_world_splits, write_splits  # noqa: E402

cfg = yaml.safe_load((ROOT / "configs" / "tasks.yaml").read_text(encoding="utf-8"))["worlds"]
out = ROOT / "configs" / "splits.json"
if out.exists():
    sys.exit(f"{out} exists: the split is frozen. Delete it only if no gameplay has been collected yet.")

splits = make_world_splits(cfg["n_seeds"], cfg["split_fractions"], cfg["split_rng_seed"])
study_worlds = {seed for seeds in splits.values() for seed in seeds}
splits["pilot"] = make_pilot_seeds(cfg["pilot_n_seeds"], cfg["pilot_rng_seed"], exclude=study_worlds)
write_splits(splits, out)
print({name: len(seeds) for name, seeds in splits.items()})
