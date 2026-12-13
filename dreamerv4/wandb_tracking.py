"""Optional W&B run lifecycle and stage-specific metric axes; CSV stays independent."""
import argparse
import json
import warnings
from pathlib import Path


class WandbTracker:
    def __init__(self, directory, *, mode="disabled", project="dreamerv4-craftax-classic",
                 entity=None, name=None, group="part1", config=None):
        if mode not in ("disabled", "offline", "online"):
            raise ValueError("W&B mode must be disabled, offline or online.")
        self.directory, self.mode = Path(directory), mode
        self.project, self.entity, self.name, self.group = project, entity, name, group
        self.config, self.run, self.log_failed = config or {}, None, False

    def __enter__(self):
        """Start at most one SDK run; disabled mode does not require the dependency."""
        if self.mode == "disabled":
            return self
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError("Install tracking dependencies: python -m pip install wandb==0.31.3") from error
        self.directory.mkdir(parents=True, exist_ok=True)
        self.run = wandb.init(
            project=self.project, entity=self.entity, name=self.name, group=self.group,
            mode=self.mode, dir=str(self.directory), config=self.config, save_code=False,
            settings=wandb.Settings(disable_git=True, console="off", init_timeout=60))
        for stage in ("tokenizer", "world_model"):
            self.run.define_metric(f"{stage}/step")
            self.run.define_metric(f"{stage}/*", step_metric=f"{stage}/step")
        print(f"[wandb] {self.mode}, run {self.run.id}", flush=True)
        if self.mode == "online":
            print(f"[wandb] {self.run.url}", flush=True)
        else:
            print(f"[wandb] local files: {self.run.dir}", flush=True)
        return self

    @property
    def info(self):
        """Small serializable run reference for checkpoints and local run metadata."""
        if self.run is None:
            return None
        return dict(id=self.run.id, project=self.run.project, entity=self.run.entity,
                    mode=self.mode, url=self.run.url if self.mode == "online" else None,
                    directory=self.run.dir)

    def update_config(self, values):
        """Attach the verified dataset split once archive preparation has completed."""
        if self.run is not None:
            self.run.config.update(values)

    def log(self, stage, step, values):
        """Use explicit per-stage X axes; let W&B manage its internal event counter."""
        if self.run is None or self.log_failed:
            return
        if stage not in ("tokenizer", "world_model"):
            raise ValueError(f"Unknown tracking stage: {stage}")
        try:
            self.run.log({f"{stage}/step": step, **{f"{stage}/{k}": v for k, v in values.items()}})
        except Exception as error:
            self.log_failed = True
            warnings.warn(f"W&B metric logging failed; local CSV continues: {error}", RuntimeWarning)

    def summarize(self, values):
        """Record final validation and local checkpoint paths without uploading model files."""
        if self.run is not None and not self.log_failed:
            self.run.summary.update(values)

    def __exit__(self, exc_type, exc_value, traceback):
        if self.run is not None:
            try:
                self.run.finish(exit_code=1 if exc_type is not None else 0)
            except Exception as error:
                warnings.warn(f"Could not finish W&B run; local outputs are retained: {error}", RuntimeWarning)


def smoke_test(directory, *, mode="offline", project="dreamerv4-craftax-classic", entity=None):
    """Create a clearly labeled synthetic tracking run; no model, data or training."""
    with WandbTracker(directory, mode=mode, project=project, entity=entity,
                      name="tracking-smoke-no-training", group="tracking-checks",
                      config=dict(synthetic=True, optimizer_updates=0, purpose="tracking connectivity check")) as tracker:
        for stage, losses in (("tokenizer", [1.0, 0.8, 0.6]), ("world_model", [2.0, 1.8, 1.6])):
            for step, loss in enumerate(losses, 1):
                tracker.log(stage, step, dict(train_loss=loss))
            tracker.log(stage, 3, dict(validation_loss=losses[-1] + 0.1))
        tracker.summarize(dict(synthetic=True, optimizer_updates=0))
        info = tracker.info
    result = dict(status="complete", synthetic=True, optimizer_updates=0, tracking=info)
    destination = Path(directory) / f"smoke-{info['id']}.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[wandb] smoke result: {destination}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic W&B connectivity check; does not train a model")
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--project", default="dreamerv4-craftax-classic")
    parser.add_argument("--entity")
    parser.add_argument("--out", type=Path, default=Path("runs/tracking-smoke"))
    options = parser.parse_args()
    smoke_test(options.out, mode=options.mode, project=options.project, entity=options.entity)
