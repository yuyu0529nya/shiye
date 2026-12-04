"""Construct time-valid search DCN features from published training events."""

import duckdb
import numpy as np


WINDOWS = (900, 7200, 86400)
LAG = 60
ORIGIN = 1700000000
STRIDE = 2**28


class Prefix:
    def __init__(self, identity, time, impressions, clicks):
        keys = self.key(identity, time)
        order = np.argsort(keys, kind="stable")
        self.key_order = keys[order]
        self.totals = np.vstack(
            (
                np.zeros((1, 2), dtype=np.int64),
                np.cumsum(np.column_stack((impressions, clicks))[order], axis=0),
            )
        )

    @staticmethod
    def key(identity, time):
        epoch = np.asarray(time, dtype=np.int64) - ORIGIN
        assert epoch.min() >= 0 and epoch.max() < STRIDE
        return np.asarray(identity, dtype=np.int64) * STRIDE + epoch

    def values(self, identity, start):
        edge = np.asarray(start, dtype=np.int64) - LAG
        right = self.key(identity, edge)
        end = self.totals[self.key_order.searchsorted(right, side="left")]
        columns = []
        for window in WINDOWS:
            left = self.key(identity, edge - window)
            beginning = self.totals[self.key_order.searchsorted(left, side="left")]
            seen, clicked = (end - beginning).T
            assert ((seen >= clicked) & (clicked >= 0)).all()
            columns.extend((np.log1p(seen), np.log1p(clicked), (clicked + 1) / (seen + 5)))
        return np.column_stack(columns).astype(np.float32)


class RollingActivity:
    def __init__(self, dataset):
        self.notes, self.users, self.source = [], [], []
        with duckdb.connect(config={"threads": "6"}) as connection:
            for task, family, timestamp in (
                ("search", "search", "search_timestamp"),
                ("recommendation", "rec", "request_timestamp"),
            ):
                field = f"{family}_result_details_with_idx"
                source = str(dataset / f"{task}_train/*.parquet")
                columns = connection.execute(
                    f"""
                    with batches as (
                        select filename as shard, file_row_number as request, user_idx, {field} as details,
                            list_max(list_transform({field}, x -> x.{timestamp})) as ended
                        from read_parquet(?, file_row_number=true, filename=true)
                    ),
                    deduplicated as (
                        select shard, request, user_idx, ended, item.note_idx as note,
                               max(case when item.click=1 then 1 else 0 end) as clicked
                        from batches, unnest(details) as t(item)
                        where ended is not null and item.note_idx is not null and item.note_idx>=0
                        group by all
                    )
                    select request, user_idx, ended, note, clicked,
                           sum(clicked) over (partition by shard, request) as user_clicks,
                           count(*) over (partition by shard, request) as user_impressions,
                           row_number() over (partition by shard, request) as pos
                    from deduplicated
                """,
                    [source],
                ).fetchnumpy()
                chosen = columns["pos"] == 1
                ended = columns["ended"]
                self.notes.append(
                    Prefix(
                        columns["note"], ended, np.ones(len(ended), dtype=np.int8), columns["clicked"]
                    )
                )
                self.users.append(
                    Prefix(
                        columns["user_idx"][chosen],
                        ended[chosen],
                        columns["user_impressions"][chosen],
                        columns["user_clicks"][chosen],
                    )
                )
                self.source.append(
                    dict(
                        task=task,
                        requests=int(chosen.sum()),
                        impressions=len(ended),
                        first_end=float(ended.min()),
                        last_end=float(ended.max()),
                    )
                )
        self.protocol = dict(
            sources=self.source,
            windows_seconds=WINDOWS,
            ingestion_lag_seconds=LAG,
            all_observations_before_request=True,
        )

    def features(self, prefix, ids, started):
        return np.concatenate([index.values(ids, started) for index in prefix], axis=1)
