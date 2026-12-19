#!/usr/bin/env python3
"""Read rocprofv3 sqlite results: PMC counters per kernel dispatch (grouped by event_id),
for the longest dispatches. Usage: prof_read.py prof_A/p_results.db [...]"""
import sqlite3, sys, collections
for db in sys.argv[1:]:
    con = sqlite3.connect(db)
    tabs = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
    T = lambda frag: next(t for t in tabs if frag in t)
    t_ev, t_info, t_kd = T("pmc_event"), T("info_pmc"), T("kernel_dispatch")
    names = {r[0]: r[1] for r in con.execute(f"select id, name from {t_info}")}
    kd = {}
    for r in con.execute(f"select event_id, start, end, grid_size_x, grid_size_y, workgroup_size_x, group_segment_size from {t_kd}"):
        kd[r[0]] = r
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for ev_id, pmc_id, value in con.execute(f"select event_id, pmc_id, value from {t_ev}"):
        agg[ev_id][names.get(pmc_id, str(pmc_id))].append(value)
    print(f"\n== {db}")
    order = sorted(agg.items(), key=lambda kv: -(kd[kv[0]][2] - kd[kv[0]][1]) if kv[0] in kd else 0)
    for ev_id, m in order[:4]:
        d = kd.get(ev_id)
        dur = (d[2] - d[1]) if d else None
        vals = {}
        for nm, v in m.items():
            nums = [x for x in v if isinstance(x, (int, float))]
            vals[nm] = round(sum(nums) / len(nums), 1) if nums else v
        print(f"  event {ev_id}: dur_ns={dur} grid={d[3]}x{d[4]} block={d[5]} lds={d[6] if d else None}")
        print("     ", vals)
