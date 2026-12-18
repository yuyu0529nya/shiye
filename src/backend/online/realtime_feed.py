"""Opt-in preview: read committed feedback on refresh, pin each scroll session."""
import json
import logging
import sqlite3
import time

import lightgbm as lgb
import numpy as np

from backend.online.realtime import Catalog, FRESH, WINDOW, protected
from backend.online.recommendation_experiment import REALTIME_EXPERIMENT
from backend.online.sequence_experiment import SequenceExperiment, mild

LOG = logging.getLogger(__name__)


def feedback(runtime, now_ms):
    # SQLite is the source of truth. Deletions and undo are visible without
    # rebuilding a cache. ts is indexed in the dedicated preview database.
    with runtime.connect() as db:
        rows = db.execute("""
            SELECT ts, user_idx, note_idx, 1 + ("like">0) + 2*(collect>0), scene='search'
            FROM behaviors WHERE ts >= ? AND ts <= ?
              AND (click>0 OR "like">0 OR collect>0)
            ORDER BY ts DESC, user_idx DESC, note_idx DESC LIMIT 50000
            """, (now_ms-WINDOW*1000, now_ms)).fetchall()
    # The query runs after commit. A previously committed event in the same ms is eligible.
    return np.asarray([((r[0]-now_ms-1)//1000,*r[1:]) for r in reversed(rows)
                       if r[0] > now_ms-WINDOW*1000], dtype=np.int64).reshape(-1,5)


class RealtimeFeed(SequenceExperiment):
    cookie_name = "shiye_realtime_visitor"
    history_arm = "preview"

    def __init__(self, directory, release, assets):
        super().__init__(directory, release)
        self.name = REALTIME_EXPERIMENT
        self.pause = directory / "pause-realtime"
        self.catalog = Catalog(assets)
        self.model = lgb.Booster(model_file=str(assets/"update.txt"))
        self.params = json.loads((assets/"policy.json").read_text())
        with np.load(assets/"base.npz",allow_pickle=False) as data:
            self.base = dict(data)
        if (not np.array_equal(self.base["users"], list(self.rows))
                or not np.array_equal(self.new,self.base["ids"])
                or not np.array_equal(self.scores,self.base["scores"])):
            raise ValueError("Mismatched serving snapshot")

    def assignment(self, visitor):
        return "preview"

    def original(self, visitor, row, excluded):
        ids = self.new[row]
        keep = [i for i,v in enumerate(ids.tolist()) if v not in excluded]
        notes = ids[keep].tolist()
        counts, history = self.history(visitor, notes)
        slate = mild(notes,self.scores[row,keep],self.topic[row,keep],self.sub[row,keep],counts,history)
        return slate, dict(zip(ids.tolist(),self.positions[row].tolist()))

    def refresh(self, visitor, runtime, row, excluded, paused):
        status = "paused" if paused else "no_recent_feedback"
        if not paused:
            events = feedback(runtime, time.time_ns() // 1_000_000)
            frame = self.catalog.frame(self.base,row,0,events,excluded)
            if frame is not None:
                pool,x,seen = frame
                counts,history = self.history(visitor,pool.tolist())
                prediction = self.model.predict(x, raw_score=True, num_threads=1)
                ids = protected(pool,x,prediction,self.params,counts,history,seen | excluded,
                                self.catalog.topic,self.catalog.sub)
                route = np.r_[self.base["fixed"][row],self.base["seq"][row,:-FRESH],pool[-FRESH:]]
                ranks = {}
                for i, note in enumerate(route.tolist(),1):
                    ranks.setdefault(note,i)
                if len(route)!=3000 or not set(ids)<=set(ranks) or len(set(ids))!=len(ids):
                    raise ValueError("Invalid real-time route")
                return ids, ranks, "updated"
        return (*self.original(visitor,row,excluded),status)

    def serve(self, request, response, pipeline, **params):
        visitor, assigned = self.identify(request,response)
        row = self.rows.get(params["user_idx"])
        served,status = "baseline","no_history"
        if row is not None:
            excluded = frozenset(params["exclude_note_ids"])
            key = (visitor,row,params["refresh_key"][:256],excluded,params["page_size"])
            now = time.monotonic()
            paused = self.pause.exists()
            with self.lock:
                cached = self.pages.get(key)
            if (cached and now < cached[0] and cached[1]==paused
                    and (params["page"]>1 or params["refresh_key"])):
                result = cached[2]
            else:
                try:
                    result = self.refresh(visitor,pipeline.runtime,row,excluded,paused)
                except (ValueError, RuntimeError, sqlite3.Error, OSError, lgb.basic.LightGBMError):
                    LOG.exception("Falling back to the sequence order")
                    ids = [v for v in self.new[row].tolist() if v not in excluded]
                    result = ids,dict(zip(self.new[row].tolist(),self.positions[row].tolist())),"fallback"
                with self.lock:
                    self.pages[key]=(now+1800,paused,result)
                    self.pages.move_to_end(key)
                    if len(self.pages)>4096:
                        self.pages.popitem(last=False)
            ids,ranks,status = result
            served = "preview" if status!="fallback" else "baseline"
            strategy = "realtime_interest" if status=="updated" else "sequence_joint_mild"
            params["sequence_slate"]=(strategy,ids,ranks)
        feed = pipeline.build_feed(**params)
        if feed["page"]==1:
            self.stamp(feed,visitor,assigned,served,status)
        return feed
