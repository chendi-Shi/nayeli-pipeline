#!/usr/bin/env python3
"""Patch EasyR1 ray_trainer.py so a single empty filtered sub-batch retries instead of crashing."""
from __future__ import annotations

import os
from pathlib import Path

ER1 = Path(os.environ.get("ER1", str(Path.home() / "chat-llm" / "EasyR1")))
RT = ER1 / "verl" / "trainer" / "ray_trainer.py"

OLD = """                if len(kept_sample_idxs) == 0:
                    raise RuntimeError("No sample is kept after filtering. Please check your data.")

                new_batch = new_batch[kept_sample_idxs]

            batch = DataProto.concat([batch, new_batch]) if batch is not None else new_batch"""

NEW = """                if len(kept_sample_idxs) == 0:
                    print(f"0 samples kept in sub-batch (try {num_try_make_batch}).")
                    max_try_make_batch = self.config.trainer.max_try_make_batch
                    if max_try_make_batch <= 0 or num_try_make_batch < max_try_make_batch:
                        continue
                    if batch is None:
                        raise RuntimeError("No sample is kept after filtering. Please check your data.")
                    print(f"Reached {max_try_make_batch=} with partial batch; continuing retry loop.")
                    continue

                new_batch = new_batch[kept_sample_idxs]

            batch = DataProto.concat([batch, new_batch]) if batch is not None else new_batch"""

src = RT.read_text(encoding="utf-8")
if "0 samples kept in sub-batch" in src:
    print("ray_trainer.py already patched for empty filtered sub-batch.")
elif OLD in src:
    RT.write_text(src.replace(OLD, NEW, 1), encoding="utf-8")
    print(f"Patched {RT} for empty filtered sub-batch retry.")
else:
    raise SystemExit(f"Could not find target block in {RT}")
