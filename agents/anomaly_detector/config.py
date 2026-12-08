from dataclasses import dataclass, field

VERSION = "a2-0.4"


@dataclass
class Config:
    window_min: int = 5
    baseline_windows: int = 288        # previous 24 h
    z_hard: float = 4.0
    z_soft: float = 2.5
    spike_volume_z: float = 3.0
    rare_min_train_count: int = 5      # seen fewer times than this in training = rare
    merge_gap_min: int = 10
    cooldown_min: int = 60             # after an alert, stay quiet on that rack (chosen on validation)
    budget_per_day: float = 6.0        # alert moments per day, measured on training only
    budget_step: float = 0.5
    budget_max_tries: int = 4
    train_fraction: float = 0.7
    # MAD is usually 0 on quiet racks; the floor decides sensitivity. Tune on training data.
    mad_floor: dict = field(default_factory=lambda: {
        "error_ratio": 0.05, "new_templates": 1.0, "rare_templates": 1.0, "log_total": 0.25})
    # signal -> (count column, minimum) before the signal may count at all
    min_count: dict = field(default_factory=lambda: {
        "error_ratio": ("errors", 3), "new_templates": ("new_templates", 2),
        "rare_templates": ("rare_templates", 2)})


# Signals that can raise an alert. log_total is only used by the load-spike gate.
SIGNALS = ["error_ratio", "new_templates", "rare_templates"]
