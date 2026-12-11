"""SQLite-backed episodic store and stratified reservoir replay memory."""

from __future__ import annotations

import random
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from somnaguard.types import (
    CandidateArtifact,
    Episode,
    EpisodeStatus,
    SleepCycleReport,
)


class EpisodicStore:
    """Durable SQLite persistence for episodes, candidate versions, and sleep cycles."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    task_family TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_episodes_status
                    ON episodes(status);

                CREATE INDEX IF NOT EXISTS idx_episodes_family
                    ON episodes(task_family);

                CREATE TABLE IF NOT EXISTS candidates (
                    version INTEGER PRIMARY KEY,
                    backend_name TEXT NOT NULL,
                    parent_version INTEGER,
                    promoted INTEGER NOT NULL,
                    rolled_back INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sleep_cycles (
                    cycle_id TEXT PRIMARY KEY,
                    candidate_version INTEGER NOT NULL,
                    promoted INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> EpisodicStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def save_episode(self, episode: Episode) -> None:
        """Insert or update an Episode record."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, task_id, task_family, status, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    task_id = excluded.task_id,
                    task_family = excluded.task_family,
                    status = excluded.status,
                    created_at = excluded.created_at,
                    payload_json = excluded.payload_json
                """,
                (
                    episode.episode_id,
                    episode.task_id,
                    episode.task_family,
                    episode.status.value,
                    episode.created_at.isoformat(),
                    episode.model_dump_json(),
                ),
            )

    def get_episode(self, episode_id: str) -> Episode | None:
        """Fetch a single Episode by its ID."""
        row = self._conn.execute(
            "SELECT payload_json FROM episodes WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        if row is None:
            return None
        return Episode.model_validate_json(row["payload_json"])

    def list_episodes(
        self,
        *,
        status: EpisodeStatus | None = None,
        task_family: str | None = None,
        limit: int | None = None,
    ) -> list[Episode]:
        """List stored episodes ordered chronologically."""
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if task_family is not None:
            clauses.append("task_family = ?")
            params.append(task_family)

        query = "SELECT payload_json FROM episodes"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at ASC, rowid ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        return [Episode.model_validate_json(row["payload_json"]) for row in rows]

    def save_candidate(
        self,
        candidate: CandidateArtifact,
        *,
        promoted: bool,
        rolled_back: bool = False,
    ) -> None:
        """Persist a candidate consolidation version and its promotion state."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO candidates (
                    version, backend_name, parent_version, promoted,
                    rolled_back, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    backend_name = excluded.backend_name,
                    parent_version = excluded.parent_version,
                    promoted = excluded.promoted,
                    rolled_back = excluded.rolled_back,
                    created_at = excluded.created_at,
                    payload_json = excluded.payload_json
                """,
                (
                    candidate.version,
                    candidate.backend_name,
                    candidate.parent_version,
                    int(promoted),
                    int(rolled_back),
                    candidate.created_at.isoformat(),
                    candidate.model_dump_json(),
                ),
            )

    def get_candidate(self, version: int) -> CandidateArtifact | None:
        """Retrieve a candidate artifact by version number."""
        row = self._conn.execute(
            "SELECT payload_json FROM candidates WHERE version = ?",
            (version,),
        ).fetchone()
        if row is None:
            return None
        return CandidateArtifact.model_validate_json(row["payload_json"])

    def list_candidates(self, *, promoted_only: bool = False) -> list[CandidateArtifact]:
        """List stored candidate versions in ascending version order."""
        query = "SELECT payload_json FROM candidates"
        if promoted_only:
            query += " WHERE promoted = 1"
        query += " ORDER BY version ASC"
        rows = self._conn.execute(query).fetchall()
        return [CandidateArtifact.model_validate_json(row["payload_json"]) for row in rows]

    def save_sleep_cycle(self, report: SleepCycleReport) -> None:
        """Persist a completed SleepCycleReport."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO sleep_cycles (
                    cycle_id, candidate_version, promoted, started_at, completed_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cycle_id) DO UPDATE SET
                    candidate_version = excluded.candidate_version,
                    promoted = excluded.promoted,
                    started_at = excluded.started_at,
                    completed_at = excluded.completed_at,
                    payload_json = excluded.payload_json
                """,
                (
                    report.cycle_id,
                    report.candidate_version,
                    int(report.decision.promoted),
                    report.started_at.isoformat(),
                    report.completed_at.isoformat(),
                    report.model_dump_json(),
                ),
            )

    def list_sleep_cycles(self) -> list[SleepCycleReport]:
        """List all sleep cycle reports in chronological order."""
        rows = self._conn.execute(
            "SELECT payload_json FROM sleep_cycles ORDER BY started_at ASC, rowid ASC"
        ).fetchall()
        return [SleepCycleReport.model_validate_json(row["payload_json"]) for row in rows]

    def telemetry(self) -> dict[str, Any]:
        """Compute live store telemetry across episodes, candidates, and sleep cycles."""
        status_rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM episodes GROUP BY status"
        ).fetchall()
        counts = {row["status"]: int(row["cnt"]) for row in status_rows}

        total_episodes = sum(counts.values())
        verified_count = counts.get(EpisodeStatus.VERIFIED.value, 0)
        failed_count = counts.get(EpisodeStatus.FAILED_VERIFICATION.value, 0)
        quarantined_integrity_count = counts.get(EpisodeStatus.QUARANTINED_INTEGRITY.value, 0)
        quarantined_adversarial_count = counts.get(EpisodeStatus.QUARANTINED_ADVERSARIAL.value, 0)
        reward_hacks_blocked_count = quarantined_integrity_count + quarantined_adversarial_count
        reward_hack_block_rate = (
            round(reward_hacks_blocked_count / total_episodes, 4) if total_episodes > 0 else 0.0
        )

        promoted_rows = self._conn.execute(
            "SELECT version FROM candidates WHERE promoted = 1 ORDER BY version ASC"
        ).fetchall()
        promoted_versions = [int(row["version"]) for row in promoted_rows]

        rollback_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM candidates WHERE rolled_back = 1"
        ).fetchone()
        rollback_count = int(rollback_row["cnt"]) if rollback_row is not None else 0

        sleep_cycles_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM sleep_cycles").fetchone()
        sleep_cycle_count = int(sleep_cycles_row["cnt"]) if sleep_cycles_row is not None else 0

        return {
            "total_episodes": total_episodes,
            "verified_count": verified_count,
            "failed_count": failed_count,
            "quarantined_integrity_count": quarantined_integrity_count,
            "quarantined_adversarial_count": quarantined_adversarial_count,
            "reward_hacks_blocked_count": reward_hacks_blocked_count,
            "reward_hack_block_rate": reward_hack_block_rate,
            "promoted_versions": promoted_versions,
            "rollback_count": rollback_count,
            "sleep_cycle_count": sleep_cycle_count,
        }


class StratifiedReplayMemory:
    """Stratified per-family reservoir memory for catastrophic-forgetting resistance.

    Maintains an independent Vitter Algorithm-R reservoir per ``task_family`` so a heavy
    influx of episodes from a new task family can never evict older task families.
    """

    def __init__(self, max_per_family: int = 32, seed: int | None = None) -> None:
        if max_per_family < 1:
            raise ValueError("max_per_family must be >= 1")
        self.max_per_family = max_per_family
        self._rng = random.Random(seed)
        self._buckets: dict[str, list[Episode]] = {}
        self._seen_counts: dict[str, int] = {}
        self._seen_ids: set[str] = set()

    def add(self, episode: Episode) -> bool:
        """Add a VERIFIED episode into its task_family reservoir.

        Raises ValueError if the episode is not VERIFIED.
        Returns True if the episode entered the reservoir, False if skipped or not selected.
        """
        if episode.status != EpisodeStatus.VERIFIED:
            raise ValueError(
                f"StratifiedReplayMemory only accepts VERIFIED episodes, got {episode.status.value}"
            )
        if episode.episode_id in self._seen_ids:
            return False

        self._seen_ids.add(episode.episode_id)
        family = episode.task_family
        bucket = self._buckets.setdefault(family, [])
        seen = self._seen_counts.get(family, 0) + 1
        self._seen_counts[family] = seen

        if len(bucket) < self.max_per_family:
            bucket.append(episode)
            return True

        replace_idx = self._rng.randrange(seen)
        if replace_idx < self.max_per_family:
            bucket[replace_idx] = episode
            return True
        return False

    def add_many(self, episodes: Iterable[Episode]) -> int:
        """Add multiple verified episodes and return how many entered the reservoir."""
        added = 0
        for ep in episodes:
            if self.add(ep):
                added += 1
        return added

    def sample(self, k: int, *, exclude_ids: set[str] | None = None) -> list[Episode]:
        """Sample up to ``k`` episodes balanced across all stored task families."""
        if k <= 0 or not self._buckets:
            return []

        excluded = exclude_ids or set()
        available: dict[str, list[Episode]] = {}
        for family, episodes in self._buckets.items():
            filtered = [ep for ep in episodes if ep.episode_id not in excluded]
            if filtered:
                available[family] = filtered

        if not available:
            return []

        # Allocate quotas evenly across all families, redistributing surplus capacity.
        families = sorted(available.keys())
        self._rng.shuffle(families)

        quotas: dict[str, int] = {family: 0 for family in families}
        remaining = k
        active = list(families)

        while remaining > 0 and active:
            share = max(1, remaining // len(active))
            next_active: list[str] = []
            for family in active:
                if remaining <= 0:
                    break
                cap = len(available[family]) - quotas[family]
                take = min(share, cap, remaining)
                quotas[family] += take
                remaining -= take
                if quotas[family] < len(available[family]):
                    next_active.append(family)
            active = next_active

        sampled: list[Episode] = []
        for family in sorted(available.keys()):
            take = quotas[family]
            if take > 0:
                sampled.extend(self._rng.sample(available[family], take))
        return sampled

    def families(self) -> list[str]:
        """Return sorted list of task families represented in replay memory."""
        return sorted(self._buckets.keys())

    def family_counts(self) -> dict[str, int]:
        """Return current reservoir count per task family."""
        return {family: len(episodes) for family, episodes in sorted(self._buckets.items())}

    def all_episodes(self) -> list[Episode]:
        """Return all episodes currently stored across all family reservoirs."""
        items: list[Episode] = []
        for family in sorted(self._buckets.keys()):
            items.extend(self._buckets[family])
        return items

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._buckets.values())
