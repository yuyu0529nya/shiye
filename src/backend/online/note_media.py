"""Map public Qilin note IDs to local images without changing the live search index."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


class NoteMedia:
    def __init__(self, index: Path, root: Path):
        self.index = index
        self.root = root.resolve()

    def lookup(self, note_ids: list[int]) -> dict[int, tuple[int, list[str]]]:
        if not note_ids or not self.index.is_file():
            return {}
        slots = ",".join("?" for _ in note_ids)
        with closing(sqlite3.connect(self.index.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(f"SELECT note_idx, paths FROM media WHERE note_idx IN ({slots})", note_ids).fetchall()
        return {note_idx: self._available(json.loads(raw)) for note_idx, raw in rows}

    def _available(self, paths: list[str]) -> tuple[int, list[str]]:
        available = []
        for path in paths:
            relative = path.removeprefix("image/")
            local = (self.root / relative).resolve()
            if self.root not in local.parents:
                continue
            try:
                info = local.stat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size > 0:
                available.append(relative)
        return len(paths), available


def build_catalog(source: Path, target: Path) -> None:
    import duckdb

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent, prefix=".media-index-") as workdir:
        temporary = Path(workdir) / target.name
        with duckdb.connect(config={"threads": "4"}) as parquet, closing(sqlite3.connect(temporary)) as database:
            database.execute("PRAGMA journal_mode = OFF")
            database.execute("PRAGMA synchronous = OFF")
            database.execute("CREATE TABLE media(note_idx INTEGER PRIMARY KEY, paths TEXT NOT NULL)")
            cursor = parquet.execute("SELECT note_idx, image_path FROM read_parquet(?) WHERE len(image_path) > 0", [str(source)])
            count = 0
            while batch := cursor.fetchmany(8192):
                database.executemany(
                    "INSERT INTO media VALUES (?, ?)",
                    ((note_idx, json.dumps(paths, separators=(",", ":"))) for note_idx, paths in batch),
                )
                count += len(batch)
            database.commit()
            if not count or database.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("The new image catalog is empty or inconsistent")
        os.link(temporary, target)
    print(f"Indexed image paths for {count:,} notes at {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_catalog(args.source, args.output)
