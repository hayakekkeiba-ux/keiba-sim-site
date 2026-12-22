"""サイト用データを作る。
入力: predictions/live/YYYY/YYYYMMDD_*.json（配信時に保存した予想）, live/YYYYMMDD/race.txt（出馬表 RA/SE）,
      live/YYYYMMDD/results/*.txt（確定 SE/HR, あれば）, data/training.parquet（調教, あれば）, data/live_bets.csv（成績台帳）
出力: site/data/YYYYMMDD.json, site/data/index.json（日付一覧と累計成績）
使い方: python site/build_data.py YYYYMMDD [--pred-dir DIR --race FILE --results FILE --training FILE --bets FILE]
"""
import sys, json, glob, argparse, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import jvdata, combo_bets

_TR_CACHE = {}

def build(day, pred_dir=None, race=None, results=None, training=None, bets=None, out=None):
    pred_dir = Path(pred_dir) if pred_dir else ROOT / "predictions" / "live" / day[:4]
    race_txt = Path(race) if race else ROOT / "live" / day / "race.txt"
    res_files = [Path(results)] if results else sorted((ROOT / "live" / day / "results").glob("*.txt")) if (ROOT / "live" / day / "results").exists() else []
    training = Path(training) if training else ROOT / "data" / "training.parquet"
    bets_csv = Path(bets) if bets else ROOT / "data" / "live_bets.csv"
    out = Path(out) if out else ROOT / "site" / "data"; out.mkdir(parents=True, exist_ok=True)
    ra = jvdata.parse_ra(race_txt); se = jvdata.parse_se(race_txt)
    ra_by_key = {r.key: r for r in ra.itertuples()}
    # 確定結果・払戻
    fin = {}; pay = {}
    for f in res_files:
        try:
            s = jvdata.parse_se(f)
            for r in s[s.fin.notna()].itertuples(): fin[(r.key, int(r.umaban))] = (int(r.fin), r.odds_fin, r.ninki_fin)
            pay.update(jvdata.parse_hr(f))
        except Exception as e: print("results parse error", f, e)
    # 調教: 直近2週の「週ごとの一番速い時計」（＝追い切り本番）を出し、本馬の過去の週ベスト平均（同じ種別）と比べる
    tr_by_k = {}
    if training.exists():
        if str(training) not in _TR_CACHE: _TR_CACHE[str(training)] = pd.read_parquet(training, columns=["tdate", "ttime", "kettou", "f4", "f3", "f1", "kind"])
        t = _TR_CACHE[str(training)]; t = t[(t.tdate < pd.Timestamp(day)) & t.f4.notna()].copy()
        t["wk"] = t.tdate.dt.to_period("W-SAT")                                  # 日曜〜土曜で1週
        wb = t.sort_values("f4").groupby(["kettou", "kind", "wk"]).head(1)        # 週ベスト（kind 別）
        wb = wb.sort_values(["kettou", "wk"])
        wb["prev_avg"] = wb.groupby(["kettou", "kind"]).f4.transform(lambda s: s.shift(1).expanding().mean())
        wb["prev_n"] = wb.groupby(["kettou", "kind"]).cumcount()
        last_wk = pd.Timestamp(day).to_period("W-SAT") - 1
        recent = wb[wb.wk >= last_wk - 3].sort_values("tdate").groupby(["kettou", "wk"]).tail(1)   # 同じ週に坂路とウッド両方なら新しい方
        recent = recent.sort_values(["kettou", "wk"], ascending=[True, False])
        tr_by_k = {k: g for k, g in recent.groupby("kettou")}
    KIND = {"W": "ウッド", "S": "坂路", "P": "ポリ", "D": "ダート", "T": "芝"}
    def training_of(kettou):
        g = tr_by_k.get(kettou)
        if g is None or len(g) == 0: return []
        rows = []
        for r in g.itertuples():
            lab = "最終追い切り" if r.wk == last_wk else f"{int((last_wk - r.wk).n)}週前"
            d = {"date": r.tdate.strftime("%m/%d"), "label": lab, "kind": KIND.get(r.kind, r.kind), "f4": round(float(r.f4), 1),
                 "f3": None if pd.isna(r.f3) else round(float(r.f3), 1), "f1": None if pd.isna(r.f1) else round(float(r.f1), 1)}
            if not pd.isna(r.prev_avg) and r.prev_n >= 2: d["vs_avg"] = round(float(r.f4 - r.prev_avg), 1)   # マイナス = いつもの追い切りより速い
            rows.append(d)
        return rows[:3]

    races = []
    for f in sorted(pred_dir.glob(f"{day}_*.json")):
        p = json.loads(f.read_text(encoding="utf-8")); key = p["key"]; r = ra_by_key.get(key)
        if "marks" not in p:                                   # 12/20 14:19 より前の保存形式（印・買い目なし）→ 印だけ再計算、買い目は空
            try: p["marks"] = {str(k): v for k, v in combo_bets.marks(pd.DataFrame(p["horses"])).items()}
            except Exception as e: print("marks error", key, e); p["marks"] = {}
            p.setdefault("picks", [])
        sek = se[se.key == key].set_index("umaban")
        H = []
        for h in p["horses"]:
            u = int(h["umaban"]); k = sek.kettou.get(u, "") if u in sek.index else ""
            d = {"u": u, "name": h["name"], "win": h["勝率"], "p3": h["3着内率"], "own": h["自前勝率"], "mk": h["市場勝率"],
                 "odds": h["単勝オッズ"], "plo": h.get("複勝下限"), "pop": int(h["人気"]) if h.get("人気") == h.get("人気") else None,
                 "flow": h.get("売れ行き"), "ev": h.get("期待値"), "mark": p["marks"].get(str(u), ""), "surf": h.get("替わり", ""),
                 "jockey": sek.jockey.get(u, "") if u in sek.index else "", "age": f"{ {'1':'牡','2':'牝','3':'セ'}.get(str(sek.sex.get(u,'')), '') }{sek.age.get(u,'')}" if u in sek.index else "",
                 "kinryo": sek.kinryo_n.get(u) if u in sek.index else None, "bataiju": sek.bataiju.get(u) if u in sek.index else None,
                 "training": training_of(k)}
            for kk in ("kinryo", "bataiju"):
                if d[kk] is not None and d[kk] != d[kk]: d[kk] = None
            fr = fin.get((key, u))
            if fr: d["fin"], d["odds_fin"], d["pop_fin"] = fr[0], (None if pd.isna(fr[1]) else fr[1]), (None if pd.isna(fr[2]) else int(fr[2]))
            H.append(d)
        H.sort(key=lambda x: -x["win"])
        # 穴馬コーナー: 6番人気以下で3着内率が高い順に3頭
        if p.get("fukuana"):
            byu = {h["u"]: h for h in H}; ana = [byu[u] for u in p["fukuana"] if u in byu]
        else:
            ana = sorted([h for h in H if h["pop"] and h["pop"] >= 6], key=lambda x: -x["p3"])[:3]
        for x in ana: x["ana3"] = True
        # NN（並走モデル）があれば
        nn = p.get("nn")
        nnd = None
        if nn:
            nnd = {"marks": nn.get("marks", {}), "picks": nn.get("picks", []), "backfill": bool(nn.get("backfill", False)),
                   "horses": [{"u": int(x["umaban"]), "own": x["自前勝率"], "win": x["勝率"], "p3": x["3着内率"]} for x in nn.get("horses", [])]}
        hon = [x for x in p["picks"] if x["区分"] == "本線"]; myo = [x for x in p["picks"] if x["区分"] != "本線"]
        def bet(x):
            hit = None
            if fin:
                f3 = {u for (kk, u), v in fin.items() if kk == key and v[0] <= 3}; f1 = [u for (kk, u), v in fin.items() if kk == key and v[0] == 1]
                f2 = {u for (kk, u), v in fin.items() if kk == key and v[0] <= 2}; g = set(x["組"])
                hit = {"単勝": g <= set(f1), "複勝": g <= f3, "ワイド": g <= f3, "馬連": g == f2, "三連複": g == f3}.get(x["券種"])
                pp = pay.get(key, {}).get(x["券種"], {}); payv = None
                if hit:
                    kk2 = tuple(sorted(g)) if len(g) > 1 else list(g)[0]
                    payv = pp.get(kk2) if isinstance(pp, dict) else None
            return {"type": x["券種"], "combo": x["組"], "p": x["確率"], "odds": x["オッズ"], "ev": x["期待値"], "hit": hit, "pay": payv if fin else None}
        result = None
        if any("fin" in h for h in H):
            top = sorted([h for h in H if "fin" in h], key=lambda h: h["fin"])[:3]
            result = {"top3": [{"u": h["u"], "name": h["name"], "fin": h["fin"], "pop": h.get("pop_fin")} for h in top],
                      "pay": {k: {("-".join(map(str, c)) if isinstance(c, tuple) else str(c)): v for c, v in d.items()} for k, d in pay.get(key, {}).items()}}
        rn = (r.rname if r is not None else "") or p["race_id"].split("_")[3]
        races.append({"id": p["race_id"], "key": key, "venue": p["race_id"].split("_")[1], "R": int(p["race_id"].split("_")[2]), "name": rn,
                      "cl": r.cl if r is not None else "", "td": r.td if r is not None else "", "dist": int(r.dist) if r is not None else None,
                      "start": f"{r.start[:2]}:{r.start[2:]}" if r is not None else "", "n": len(H),
                      "odds_time": f"{p['odds_time'][4:6]}:{p['odds_time'][6:8]}" if p.get("odds_time") else "", "asof": p.get("asof", ""),
                      "marks": p["marks"], "horses": H, "hon": [bet(x) for x in hon], "myo": [bet(x) for x in myo], "nn": nnd, "result": result,
                      "ana3": [x["u"] for x in ana]})
    races.sort(key=lambda r: (r["start"], r["venue"]))

    # 成績（台帳から）
    record = None
    if bets_csv.exists():
        B = pd.read_csv(bets_csv); B["day"] = B.day.astype(str)
        def agg(d):
            g = d.groupby("区分").agg(n=("的中", "size"), hit=("的中", "sum"), pay=("払戻", "sum")).reset_index()
            g["roi"] = (g.pay / (g.n * 100) * 100).round(0); return [{"k": r.区分, "n": int(r.n), "hit": int(r.hit), "roi": float(r.roi)} for r in g.itertuples()]
        core = B[~B.区分.str.contains("人気")]
        record = {"today": agg(core[core.day == day]), "total": agg(core), "days": sorted(core.day.unique().tolist()),
                  "by_day": [{"day": d, "n": int(len(g)), "roi": float(round(g.払戻.sum() / (len(g) * 100) * 100, 0))} for d, g in core[core.区分.isin(["◎単勝", "◎複勝", "本線_ワイド", "本線_馬連", "本線_三連複", "本線_複勝"])].groupby("day")]}

    json.dump({"day": day, "label": f"{int(day[4:6])}/{int(day[6:8])}", "built": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "races": races, "record": record},
              open(out / f"{day}.json", "w", encoding="utf-8"), ensure_ascii=False)
    idx_f = out / "index.json"; idx = json.loads(idx_f.read_text(encoding="utf-8")) if idx_f.exists() else {"days": []}
    idx["days"] = sorted(set(idx["days"]) | {day}, reverse=True); idx["latest"] = idx["days"][0]; idx["record"] = record
    idx_f.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print("wrote", out / f"{day}.json", len(races), "races;", "results" if fin else "no results", "; training", "yes" if tr_by_k else "no")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("day"); ap.add_argument("--pred-dir"); ap.add_argument("--race"); ap.add_argument("--results")
    ap.add_argument("--training"); ap.add_argument("--bets"); ap.add_argument("--out")
    a = ap.parse_args()
    build(a.day, a.pred_dir, a.race, a.results, a.training, a.bets, a.out)
