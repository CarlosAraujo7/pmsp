"""Testes da auditoria do potencial (analysis/report_entrada296_potential_audit.py): P_het com validacao cruzada, P_dyn, e o resumo por hospedeiro em unidades de margem."""
import json

import numpy as np
import pandas as pd

from analysis import report_entrada296_potential_audit as AU


def frame(fun, keys, mu, rng, insts=range(1, 6), noise=0.02):
    rows = []
    for inst in insts:
        for s in range(3):
            for k in keys:
                rows.append(dict(fun=fun, inst=inst, seed_i=s, method=k, lg=mu(inst, k) + noise * rng.standard_normal()))
    return rows


def test_het_potential_zero_for_a_homogeneous_class_and_large_for_instance_specific_best_arms():
    rng = np.random.default_rng(1)
    keys = [f"arm{a}" for a in range(5)]
    rows = frame(1, keys, lambda i, k: -3.0 if k == "arm2" else -1.0, rng) + frame(2, keys, lambda i, k: -3.0 if k == f"arm{i % 3}" else -1.0, rng)
    P = AU.het_potential(pd.DataFrame(rows), "method", keys)
    assert abs(P[1]) < 0.05 and P[2] > 1.0


def test_dyn_headroom_uses_only_schedule_candidates():
    lad = []
    for f in (1, 2):
        for nm, mu in ((json.dumps(["sched", [[0, 1], [250, 2]]], separators=(",", ":")), -2.0 - 0.5 * (f == 2)), (json.dumps(["mix", [0.5, 0.5]], separators=(",", ":")), -9.0)):
            for i in range(1, 6):
                lad.append(dict(fun=f, spec=nm, lg=mu))
    single = pd.Series({1: -2.0, 2: -2.0})
    H = AU.dyn_headroom(single, pd.DataFrame(lad), [1, 2])
    assert abs(H[1]) < 1e-12 and abs(H[2] - 0.5) < 1e-12                       # the (much better) mixture is ignored


def test_summary_counts_and_pooled_quantities():
    cells = pd.DataFrame([
        dict(host="lab", cell="a", phi=3.0, net=1.0, net_alt=-4.0),
        dict(host="lab", cell="b", phi=0.3, net=0.0, net_alt=-0.5),
        *[dict(host="de_pc", cell=f"f{k}", phi=0.0, net=0.0, net_alt=-0.2) for k in range(8)],
        dict(host="de_pc", cell="f9", phi=0.5, net=0.9, net_alt=0.1),        # potential 5 margins, net 9 margins: inside the bound
        dict(host="sched", cell="s1", phi=0.0, net=-0.2, net_alt=-0.3),
        dict(host="sched", cell="s2", phi=0.0, net=0.3, net_alt=-0.1),      # net 6 margins above potential + margin: violation
    ])
    c, S = AU.summarize(cells)
    pc = S[S.host == "de_pc"].iloc[0]
    assert pc.n_cells == 9 and pc.cells_with_potential == 1 and pc.with_potential_net_beyond == 1 and pc.cells_without_potential == 8 and pc.without_potential_net_beyond == 0
    assert abs(pc.with_potential_net_mean - 0.9) < 1e-12
    sc = S[S.host == "sched"].iloc[0]
    assert sc.net_beyond == 1 and sc.net_below == 1 and sc.cells_without_potential == 2 and sc.without_potential_net_beyond == 1
    lb = S[S.host == "lab"].iloc[0]
    assert lb.cells_with_potential == 1 and lb.cells_without_potential == 1                       # 3.0 points is above the 0.5 margin, 0.3 is below it
    assert c[c.host == "lab"].m.eq(0.5).all() and abs(c[(c.host == "de_pc") & (c.cell == "f9")].phi_n.iloc[0] - 5.0) < 1e-12
