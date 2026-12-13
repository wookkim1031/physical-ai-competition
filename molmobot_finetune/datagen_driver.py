"""Run a MolmoSpaces data-generation config with overrides (workers, output dir, seed, houses).

molmo_spaces.data_generation.main accepts only the config name, so this driver builds the config object,
applies the overrides and hands it to the same ParallelRolloutRunner. Output layout is what MolmoBot's
SynthmanipDataset reads: <output_dir>/<Config>/<timestamp>/house_*/trajectories*.h5 (+ mp4 per camera).
"""
import argparse
import datetime
import os
from pathlib import Path

from molmo_spaces.data_generation.config_registry import get_config_class
from molmo_spaces.data_generation.main import auto_import_configs
from molmo_spaces.data_generation.pipeline import ParallelRolloutRunner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config", help="registered config name, e.g. FrankaOpenDataGenConfig")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--num-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--samples-per-house", type=int, default=None, help="episodes to attempt per scene")
    p.add_argument("--house-start", type=int, default=0, help="slice of the house index list (for sharding)")
    p.add_argument("--house-count", type=int, default=None)
    p.add_argument("--keep-failures", action="store_true", help="also save failed trajectories")
    p.add_argument("--log-level", default="info")
    a = p.parse_args()

    auto_import_configs()
    cfg = get_config_class(a.config)()
    cfg.num_workers = a.num_workers
    cfg.log_level = a.log_level
    cfg.use_wandb = False
    cfg.filter_for_successful_trajectories = not a.keep_failures
    if a.seed is not None:
        cfg.seed = a.seed
    if a.samples_per_house is not None:
        cfg.task_sampler_config.samples_per_house = a.samples_per_house
    if a.house_count is not None or a.house_start:
        from molmo_spaces.molmo_spaces_constants import get_scenes

        # The sampler's default house_inds is a 4-house demo list, so sharding always slices the FULL scene index.
        inds = sorted(get_scenes(cfg.scene_dataset, cfg.data_split)[cfg.data_split].keys())
        end = None if a.house_count is None else a.house_start + a.house_count
        cfg.task_sampler_config.house_inds = list(inds)[a.house_start:end]
        assert cfg.task_sampler_config.house_inds, f"empty house shard {a.house_start}:{end} of {len(inds)} houses"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg.output_dir = a.output_dir / a.config / f"{stamp}_h{a.house_start}"
    os.makedirs(cfg.output_dir, exist_ok=True)
    cfg.save_config()
    print(f"[driver] {a.config}: workers={cfg.num_workers} seed={cfg.seed} "
          f"houses={'all' if cfg.task_sampler_config.house_inds is None else len(cfg.task_sampler_config.house_inds)} "
          f"samples/house={cfg.task_sampler_config.samples_per_house} -> {cfg.output_dir}", flush=True)
    succ, total = ParallelRolloutRunner(cfg).run()
    print(f"[driver] done: {succ}/{total} successful episodes saved under {cfg.output_dir}", flush=True)


if __name__ == "__main__":
    main()
