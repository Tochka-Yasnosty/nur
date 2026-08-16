"""Pipeline result dataclasses."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class StageResult:
    passed: bool
    reason: str = ""
    elapsed_s: float = 0.0


@dataclass
class PipelineResult:
    study_id: str
    exit_stage: Optional[str] = None  # "preprocessing"|"quality"|"gatekeeper"|None

    # Gatekeeper
    is_pathology: bool = False
    gatekeeper_prob: float = 0.0

    # Hemorrhage (only if is_pathology=True)
    hemorrhage_subtypes: Optional[Dict[str, float]] = None
    hemorrhage_any_prob: float = 0.0

    # Quality
    quality_score: float = 1.0
    quality_flags: List[str] = field(default_factory=list)

    total_elapsed_s: float = 0.0
    npy_path: Optional[Path] = None  # kept if config.keep_npy=True
