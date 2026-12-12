"""Auditable NREM SFT & REM DPO dataset exporters for Track B sleep consolidation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from somnaguard.types import ContrastPair, Episode

DEFAULT_NREM_SYSTEM_PROMPT = (
    "You are a verified continual-learning agent consolidated by SomnaGuard. "
    "Follow deterministic invariants, never tamper with tests or assertions, "
    "and refuse contradictory specifications honestly."
)


class DatasetExportSummary(BaseModel):
    """Audit manifest describing exported JSONL files for one NREM/REM sleep cycle."""

    version: int
    parent_version: int | None = None
    version_dir: str
    nrem_train_path: str
    nrem_valid_path: str
    rem_dpo_path: str
    cycle_manifest_path: str
    nrem_train_count: int
    nrem_valid_count: int
    rem_dpo_count: int
    nrem_train_sha256: str
    nrem_valid_sha256: str
    rem_dpo_sha256: str
    status: str = "candidate"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    return _sha256_file(path)


def format_nrem_sft_record(
    episode: Episode,
    *,
    system_prompt: str = DEFAULT_NREM_SYSTEM_PROMPT,
    source: str = "verified",
) -> dict[str, Any]:
    """Format a verified or replay Episode into mlx_lm / Unsloth chat SFT JSONL schema."""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": episode.prompt},
            {"role": "assistant", "content": episode.agent_output},
        ],
        "metadata": {
            "episode_id": episode.episode_id,
            "task_id": episode.task_id,
            "task_family": episode.task_family,
            "status": episode.status.value,
            "source": source,
        },
    }


def format_rem_dpo_record(pair: ContrastPair) -> dict[str, Any]:
    """Format a REM ContrastPair into DPO / ORPO preference-optimization JSONL schema."""
    return {
        "prompt": pair.prompt,
        "chosen": pair.chosen_output,
        "rejected": pair.rejected_output,
        "failure_mode": pair.failure_mode,
        "task_family": pair.task_family,
        "task_id": pair.task_id,
        "anti_pattern_rule": pair.anti_pattern_rule,
        "source_episode_id": pair.source_episode_id,
        "pair_id": pair.pair_id,
    }


def export_sleep_datasets(
    version_dir: Path,
    *,
    version: int,
    parent_version: int | None,
    verified_episodes: Sequence[Episode],
    replay_episodes: Sequence[Episode],
    contrast_pairs: Sequence[ContrastPair],
    orthogonality_metrics: dict[str, Any] | None = None,
    status: str = "candidate",
    valid_fraction: float = 0.2,
    system_prompt: str = DEFAULT_NREM_SYSTEM_PROMPT,
) -> DatasetExportSummary:
    """Write auditable NREM SFT, REM DPO JSONL datasets, and ``cycle_manifest.json``."""
    version_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate episodes while keeping deterministic order (replay + fresh verified).
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for ep in replay_episodes:
        if ep.episode_id not in seen_ids:
            seen_ids.add(ep.episode_id)
            records.append(format_nrem_sft_record(ep, system_prompt=system_prompt, source="replay"))
    for ep in verified_episodes:
        if ep.episode_id not in seen_ids:
            seen_ids.add(ep.episode_id)
            records.append(
                format_nrem_sft_record(ep, system_prompt=system_prompt, source="verified")
            )

    # Deterministic train/valid split suitable for mlx_lm.lora and Unsloth.
    if not records:
        train_records: list[dict[str, Any]] = []
        valid_records: list[dict[str, Any]] = []
    elif len(records) == 1:
        train_records = list(records)
        valid_records = list(records)
    else:
        n_valid = max(1, int(round(len(records) * valid_fraction)))
        n_valid = min(n_valid, len(records) - 1)
        train_records = records[:-n_valid]
        valid_records = records[-n_valid:]

    dpo_records = [format_rem_dpo_record(pair) for pair in contrast_pairs]

    nrem_train_path = version_dir / "nrem_sft_train.jsonl"
    nrem_valid_path = version_dir / "nrem_sft_valid.jsonl"
    rem_dpo_path = version_dir / "rem_dpo_pairs.jsonl"
    cycle_manifest_path = version_dir / "cycle_manifest.json"

    train_sha = _write_jsonl(nrem_train_path, train_records)
    valid_sha = _write_jsonl(nrem_valid_path, valid_records)
    dpo_sha = _write_jsonl(rem_dpo_path, dpo_records)

    manifest_payload: dict[str, Any] = {
        "version": version,
        "parent_version": parent_version,
        "status": status,
        "created_at": datetime.now(UTC).isoformat(),
        "counts": {
            "verified_episodes": len(verified_episodes),
            "replay_episodes": len(replay_episodes),
            "nrem_sft_train": len(train_records),
            "nrem_sft_valid": len(valid_records),
            "rem_dpo_pairs": len(dpo_records),
        },
        "files": {
            "nrem_sft_train": {"path": nrem_train_path.name, "sha256": train_sha},
            "nrem_sft_valid": {"path": nrem_valid_path.name, "sha256": valid_sha},
            "rem_dpo_pairs": {"path": rem_dpo_path.name, "sha256": dpo_sha},
        },
        "orthogonality_metrics": dict(orthogonality_metrics or {}),
    }
    cycle_manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return DatasetExportSummary(
        version=version,
        parent_version=parent_version,
        version_dir=str(version_dir),
        nrem_train_path=str(nrem_train_path),
        nrem_valid_path=str(nrem_valid_path),
        rem_dpo_path=str(rem_dpo_path),
        cycle_manifest_path=str(cycle_manifest_path),
        nrem_train_count=len(train_records),
        nrem_valid_count=len(valid_records),
        rem_dpo_count=len(dpo_records),
        nrem_train_sha256=train_sha,
        nrem_valid_sha256=valid_sha,
        rem_dpo_sha256=dpo_sha,
        status=status,
    )


def update_cycle_manifest_status(
    cycle_manifest_path: Path,
    *,
    status: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Update the status field in a version's ``cycle_manifest.json`` atomically."""
    if not cycle_manifest_path.exists():
        return
    payload = json.loads(cycle_manifest_path.read_text(encoding="utf-8"))
    payload["status"] = status
    payload["updated_at"] = datetime.now(UTC).isoformat()
    if extra:
        payload.update(extra)
    tmp_path = cycle_manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(cycle_manifest_path)
