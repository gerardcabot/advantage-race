from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CACHE_DIR = Path(".cache/advantage_race")


@dataclass(frozen=True)
class GamePaths:
    cache_dir: Path
    game_id: int

    @property
    def raw_dir(self) -> Path:
        return self.cache_dir / "raw" / str(self.game_id)

    @property
    def events(self) -> Path:
        return self.raw_dir / f"{self.game_id}_dynamic_events.json"

    @property
    def game_data(self) -> Path:
        return self.raw_dir / f"{self.game_id}_game_data.json"

    @property
    def tracking(self) -> Path:
        return self.raw_dir / f"{self.game_id}_tracking_data.jsonl.gz"

    @property
    def tracking_pointer(self) -> Path:
        return self.raw_dir / f"{self.game_id}_tracking_data.lfs_pointer"

    @property
    def tracking_verified(self) -> Path:
        return self.raw_dir / f"{self.game_id}_tracking_data.verified.json"

    @property
    def aliases(self) -> Path:
        return self.cache_dir / "raw" / "player_id_aliases.csv"

    @property
    def parquet_dir(self) -> Path:
        return self.cache_dir / "parquet" / str(self.game_id)

    def parquet(self, table: str, key: str) -> Path:
        return self.parquet_dir / f"{table}_{key}.parquet"

    @property
    def smoothed_dir(self) -> Path:
        return self.parquet_dir / "smoothed"

    def smoothed(self, table: str, key: str) -> Path:
        return self.smoothed_dir / f"{table}_{key}.parquet"

    def smoothed_meta(self, key: str) -> Path:
        return self.smoothed_dir / f"meta_{key}.json"

    @property
    def episodes_dir(self) -> Path:
        return self.parquet_dir / "episodes"

    def episodes(self, table: str, key: str) -> Path:
        return self.episodes_dir / f"{table}_{key}.parquet"

    def episodes_meta(self, key: str) -> Path:
        return self.episodes_dir / f"meta_{key}.json"
