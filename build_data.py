"""サイト用データを作る（v2: 出馬表ベース。予想が無い日でも出馬表・調教・過去走を出す）。
入力: live/YYYYMMDD/race.txt（RA/SE 出馬表, 必須）, predictions/live/YYYY/YYYYMMDD_*.json（配信時に保存した予想, あれば）,
      live/YYYYMMDD/results/*.txt（確定 SE/HR, あれば）, live/YYYYMMDD/odds/*（15分前オッズ, あれば）,
      data/training.parquet（調教）, 過去走DB（db.load_runs: 各馬の過去5走）, data/live_bets.csv（成績台帳）
出力: site/data/YYYYMMDD.json, site/data/index.json（日付一覧と累計成績）
使い方: python site/build_data.py YYYYMMDD   /  from build_data import build; build(day)
"""
import sys, json, argparse, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import jvdata, combo_bets

_CACHE = {}
WD = "月火水木金土日"
SEX = {"1": "牡", "2": "牝", "3": "セ"}
TOZAI = {"1": "美浦", "2": "栗東", "3": "地方", "4": "外国"}
KIND = {"W": "ウッド", "S": "坂路", "P": "ポリ", "D": "ダート", "T": "芝", "坂路": "坂路"}


def _runs():
    if "runs" not in _CACHE:
        try:
            from db import load_runs
            r = load_runs()
            keep = ["kettou", "dt", "ba", "rname", "cl", "td", "dist", "baba", "fin", "n", "ninki", "odds", "jockey", "kinryo_n", "t", "agari", "c1", "c2", "c3", "c4", "sa", "bataiju"]
            r = r[[c for c in keep if c in r.columns]].copy(); r["kettou"] = r.kettou.astype(str)
            r = r.sort_values("dt"); _CACHE["runs"] = {k: g for k, g in r.groupby("kettou")}
        except Exception as e:
            print("runs load error:", e); _CACHE["runs"] = None
    return _CACHE["runs"]


def _training(path):
    if str(path) not in _CACHE:
        _CACHE[str(path)] = pd.read_parquet(path, columns=["tdate", "ttime", "kettou", "f6", "f5", "f4", "f3", "f2", "f1", "kind"]) if Path(path).exists() else None
    return _CACHE[str(path)]


def _num(x, d=1):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)): return None
        return round(float(x), d)
    except Exception: return None


def _time(t):
    if t is None or t != t: return None
    t = float(t); return f"{int(t // 60)}:{t % 60:04.1f}"


def history_of(runs, kettou, day, n=5):
    if runs is None or not kettou: return []
    g = runs.get(kettou)
    if g is None: return []
    g = g[g.dt < pd.Timestamp(day)].tail(n)
    out = []
    for r in g.iloc[::-1].itertuples():
        pas = "-".join(str(int(x)) for x in (r.c1, r.c2, r.c3, r.c4) if x == x)
        out.append({"date": r.dt.strftime("%y.%m.%d"), "ba": r.ba, "rname": str(r.rname)[:12], "cl": r.cl, "course": f"{r.td}{int(r.dist)}", "baba": r.baba,
                    "fin": int(r.fin) if r.fin == r.fin else None, "n": int(r.n) if r.n == r.n else None, "pop": int(r.ninki) if r.ninki == r.ninki else None,
                    "odds": _num(r.odds), "jockey": r.jockey, "kin": _num(r.kinryo_n), "time": _time(r.t), "agari": _num(r.agari), "pass": pas,
                    "sa": _num(r.sa), "bw": int(r.bataiju) if r.bataiju == r.bataiju else None})
    return out


def training_of(tr, kettou, day):
    """tr: {kettou: DataFrame}（build 内で当日の馬だけに絞った辞書）"""
    if tr is None or not kettou or kettou not in tr: return []
    t = tr[kettou]; t = t[(t.tdate < pd.Timestamp(day)) & t.f4.notna()]
    if t.empty: return []
    t = t.copy(); t["wk"] = t.tdate.dt.to_period("W-SAT"); last_wk = pd.Timestamp(day).to_period("W-SAT") - 1
    wb = t.sort_values("f4").groupby(["kind", "wk"]).head(1).sort_values(["wk"])
    wb["prev_avg"] = wb.groupby("kind").f4.transform(lambda s: s.shift(1).expanding().mean()); wb["prev_n"] = wb.groupby("kind").cumcount()
    rec = wb[wb.wk >= last_wk - 3].sort_values("tdate").groupby("wk").tail(1).sort_values("wk", ascending=False)
    rows = []
    for r in rec.itertuples():
        lab = "最終追い切り" if r.wk == last_wk else f"{int((last_wk - r.wk).n)}週前"
        d = {"date": r.tdate.strftime("%m/%d"), "label": lab, "kind": KIND.get(r.kind, r.kind), "f4": _num(r.f4), "f3": _num(r.f3), "f1": _num(r.f1)}
        if r.prev_avg == r.prev_avg and r.prev_n >= 2: d["vs_avg"] = round(float(r.f4 - r.prev_avg), 1)
        rows.append(d)
    return rows[:3]


def _wk(d):  # 月曜始まりの週の月曜。土日のレースなら その週の月〜日がレース週、最終追い切り＝水木、1週前＝前の週の水木、直前の日曜＝前の週の日曜
    return (pd.Timestamp(d) - pd.Timedelta(days=pd.Timestamp(d).weekday())).normalize()


def score_training(t, day, last_race):
    """調教採点（10点満点, 基準の足し算）。t: この馬の調教 DataFrame。last_race: 前走日（無ければ None）
       A 終いの脚(1週前追い切りのラスト2Fの速い方)、C 全体時計(ウッド6F/坂路4F)、D 乗り込み量(中間12本以上)、E 直前日曜の坂路、
       最終追い切り後の補正(終い1Fの落ち込み)。B 併せ馬・F 陣営コメントはデータが無いので 0（未取得）。"""
    if t is None or t.empty: return None
    rd = pd.Timestamp(day); race_wk = _wk(rd); prev_wk = race_wk - pd.Timedelta(days=7)
    t = t[t.tdate < rd].copy()
    if t.empty: return None
    t["wd"] = t.tdate.dt.day_of_week                   # 月=0 … 日=6
    def last1f(r):                                      # ラスト2Fのうち速い方の1F
        c = [x for x in (r.f1, (r.f2 - r.f1) if r.f2 == r.f2 and r.f1 == r.f1 else np.nan) if x == x and x > 0]
        return min(c) if c else np.nan
    def a_pts(kind, v):
        if v != v: return 0.0
        th = [(11.3, 2.0), (11.7, 1.5), (12.0, 1.0), (12.4, 0.5)] if kind == "W" else [(12.2, 2.0), (12.6, 1.5), (13.0, 1.0), (13.4, 0.5)]
        for lim, p in th:
            if v <= lim + 1e-9: return p
        return 0.0
    def c_pts(kind, r, pool):
        if kind == "W":
            v = r.f6 if r.f6 == r.f6 else (pool.f6.dropna().min() if len(pool) else np.nan)
            if v != v: return 0.5, "6F時計なし→+0.5"
            return (1.0 if v < 82 else 0.5 if v < 86 else 0.0), f"6F {v:.1f}"
        v = r.f4
        if v != v: return 0.0, "時計不明"
        return (1.0 if v < 53 else 0.5 if v < 56 else 0.0), f"4F {v:.1f}"
    notes = []; sc = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0, "F": 0.0, "adj": 0.0}
    # 中間 = 前走翌日〜レース前週の土曜
    mid = t[(t.tdate < race_wk)] if last_race is None else t[(t.tdate > pd.Timestamp(last_race)) & (t.tdate < race_wk)]
    if last_race is None: mid = mid[mid.tdate >= race_wk - pd.Timedelta(days=21)]
    n_mid = int(len(mid)); sc["D"] = 0.5 if n_mid >= 12 else 0.0
    # 1週前追い切り: レース前週の水・木で一番強い（4F が速い）1本。無ければ前週の最速で代用（注記）
    pw = t[(t.tdate >= prev_wk) & (t.tdate < race_wk)]
    cand = pw[pw.wd.isin([2, 3])]
    note1 = ""
    if cand.empty and not pw.empty: cand = pw; note1 = "1週前は水木以外の時計で代用"
    one = None
    if not cand.empty:
        one = cand.sort_values("f4").iloc[0]; v = last1f(one); sc["A"] = a_pts(one.kind, v)
        c, cn = c_pts(one.kind, one, pw[pw.kind == one.kind]); sc["C"] = c
        notes.append(f"1週前 {one.tdate:%m/%d} {('ウッド' if one.kind == 'W' else '坂路')} 4F {one.f4:.1f} 終い {v:.1f}" if v == v else f"1週前 {one.tdate:%m/%d} 終い不明"); notes.append(cn)
        if note1: notes.append(note1)
    else:
        notes.append("1週前に強めなし")
    # E 直前の日曜の坂路（レース週の前の日曜）
    sun = t[(t.tdate == race_wk - pd.Timedelta(days=1)) & (t.kind == "坂路")]
    if not sun.empty:
        v = sun.f4.min(); sc["E"] = 1.0 if v < 54 else 0.5 if v < 57 else 0.0; notes.append(f"日曜坂路 4F {v:.1f}")
    # 最終追い切り（レース週の水・木）後の補正
    fin_w = t[(t.tdate >= race_wk) & t.wd.isin([2, 3])]
    final = None
    if not fin_w.empty and one is not None:
        final = fin_w.sort_values("f4").iloc[0]; v1 = last1f(one); v2 = last1f(final)
        if v1 == v1 and v2 == v2:
            d = v2 - v1; sc["adj"] = 0.5 if d <= 0.2 else (-0.5 if d >= 0.5 else 0.0)
            notes.append(f"最終 {final.tdate:%m/%d} 終い {v2:.1f}（1週前比 {d:+.1f}）")
    total = 5.0 + sum(sc.values()); total = round(min(10.0, max(0.0, total)) * 2) / 2
    return {"total": total, **{k: sc[k] for k in ("A", "B", "C", "D", "E", "F", "adj")}, "n_mid": n_mid, "notes": "／".join(notes),
            "final": final is not None, "has_week": one is not None}


def last_odds(day, key):
    """live/YYYYMMDD/odds の最新 O1 → {umaban: (単勝, 人気, 複勝下限, 複勝上限)}, 時刻"""
    d = ROOT / "live" / day / "odds"
    if not d.exists(): return {}, ""
    fs = sorted(d.glob(f"{key}_*.txt"))
    if not fs: return {}, ""
    try:
        snap, ts = jvdata.parse_o1(fs[-1]); return snap, (f"{ts[4:6]}:{ts[6:8]}" if ts else "")
    except Exception: return {}, ""


def build(day, pred_dir=None, race=None, results=None, training=None, bets=None, out=None):
    pred_dir = Path(pred_dir) if pred_dir else ROOT / "predictions" / "live" / day[:4]
    race_txt = Path(race) if race else ROOT / "live" / day / "race.txt"
    res_files = [Path(results)] if results else (sorted((ROOT / "live" / day / "results").glob("*.txt")) if (ROOT / "live" / day / "results").exists() else [])
    training = Path(training) if training else ROOT / "data" / "training.parquet"
    bets_csv = Path(bets) if bets else ROOT / "data" / "live_bets.csv"
    out = Path(out) if out else ROOT / "site" / "data"; out.mkdir(parents=True, exist_ok=True)
    if not race_txt.exists(): raise FileNotFoundError(race_txt)

    ra = jvdata.parse_ra(race_txt); se = jvdata.parse_se(race_txt)
    ra = ra[(ra.ymd == day) & (ra.td != "障") & (ra.dist > 0)]
    # 東西（SE 84 バイト目）
    tozai = {}
    for b in jvdata._b(race_txt):
        if b.startswith(b"SE"): tozai[(b[11:27].decode(), int(b[28:30].decode() or 0))] = TOZAI.get(b[84:85].decode(), "")
    fin, pay, bwr = {}, {}, {}
    for f in res_files:
        try:
            s = jvdata.parse_se(f)
            for r in s[s.fin.notna()].itertuples(): fin[(r.key, int(r.umaban))] = int(r.fin)
            for r in s[s.bataiju.notna()].itertuples(): bwr[(r.key, int(r.umaban))] = int(r.bataiju)
            pay.update(jvdata.parse_hr(f))
        except Exception as e: print("results parse error", f, e)
    preds = {}
    for f in sorted(pred_dir.glob(f"{day}_*.json")):
        p = json.loads(f.read_text(encoding="utf-8")); preds[p["key"]] = p
    ams = {}                                                      # 朝予想（9:00・自前のみ, morning.py）
    for f in sorted((ROOT / "predictions" / "morning" / day[:4]).glob(f"{day}_*.json")):
        try: a = json.loads(f.read_text(encoding="utf-8")); ams[a["key"]] = a
        except Exception as e: print("morning parse error", f, e)
    runs = _runs(); tr_all = _training(training)
    ks = set(se.kettou.astype(str)); tr = ({k: g for k, g in tr_all[tr_all.kettou.isin(ks)].groupby("kettou")} if tr_all is not None else None)

    races = []
    for r in ra.itertuples():
        key = r.key; s = se[se.key == key].sort_values("umaban"); p = preds.get(key)
        if p is not None and "marks" not in p:
            try: p["marks"] = {str(k): v for k, v in combo_bets.marks(pd.DataFrame(p["horses"])).items()}
            except Exception: p["marks"] = {}
            p.setdefault("picks", [])
        ph = {int(h["umaban"]): h for h in p["horses"]} if p else {}
        am = ams.get(key); ah = {int(h["umaban"]): h for h in am["horses"]} if am else {}
        snap, otime = last_odds(day, key)
        H = []
        for x in s.itertuples():
            u = int(x.umaban); h = ph.get(u, {})
            o = snap.get(u, (np.nan, None, np.nan, np.nan))
            d = {"u": u, "waku": int(x.waku), "name": x.name, "sexage": f"{SEX.get(str(x.sex), '')}{x.age}", "kinryo": _num(x.kinryo_n), "jockey": x.jockey,
                 "trainer": x.trainer, "shozoku": tozai.get((key, u), ""), "bw": (int(x.bataiju) if x.bataiju == x.bataiju else bwr.get((key, u))), "blinker": bool(x.blinker),
                 "scratched": x.abnormal not in ("0", ""),
                 "odds": _num(h.get("単勝オッズ")) if h else _num(o[0]), "pop": (int(h["人気"]) if h and h.get("人気") == h.get("人気") else (o[1] if o[1] else None)),
                 "plo": _num(h.get("複勝下限")) if h else _num(o[2]),
                 "training": training_of(tr, x.kettou, day), "hist": history_of(runs, str(x.kettou), day)}
            d["tscore"] = score_training(tr.get(x.kettou) if tr else None, day, (pd.Timestamp("20" + d["hist"][0]["date"].replace(".", "")) if d["hist"] else None))
            if am and u in ah:
                a = ah[u]; d.update({"am_win": a["勝率"], "am_p3": a["3着内率"], "am_mark": am["marks"].get(str(u), ""), "am_nn_mark": am["nn_marks"].get(str(u), ""),
                                     "am_nn_win": a.get("NN勝率"), "am_nn_p3": a.get("NN3着内率")})
            if h:
                d.update({"win": h["勝率"], "p3": h["3着内率"], "own": h["自前勝率"], "mk": h["市場勝率"], "ev": h.get("期待値"), "mark": p["marks"].get(str(u), ""),
                          "surf": h.get("替わり", ""), "flow": h.get("売れ行き")})
            if (key, u) in fin: d["fin"] = fin[(key, u)]
            H.append(d)
        H.sort(key=lambda z: (-(z.get("win") or z.get("am_win") or 0), z["u"]))
        # 複穴
        if p and p.get("fukuana"): ana3 = [int(u) for u in p["fukuana"]]
        elif p: ana3 = [z["u"] for z in sorted([z for z in H if z.get("pop") and z["pop"] >= 6 and "p3" in z], key=lambda z: -z["p3"])[:3]]
        else: ana3 = []
        nn = p.get("nn") if p else None
        nnd = {"marks": nn.get("marks", {}), "picks": nn.get("picks", []), "backfill": bool(nn.get("backfill", False)),
               "horses": [{"u": int(z["umaban"]), "own": z["自前勝率"], "win": z["勝率"], "p3": z["3着内率"]} for z in nn.get("horses", [])]} if nn else None
        def bet(x):
            hit = None; payv = None
            if fin:
                f3 = {u for (kk, u), v in fin.items() if kk == key and v <= 3}; f1 = {u for (kk, u), v in fin.items() if kk == key and v == 1}
                f2 = {u for (kk, u), v in fin.items() if kk == key and v <= 2}; g = set(x["組"])
                hit = {"単勝": g <= f1, "複勝": g <= f3, "ワイド": g <= f3, "馬連": g == f2, "三連複": g == f3}.get(x["券種"])
                pp = pay.get(key, {}).get(x["券種"], {})
                if hit: payv = pp.get(tuple(sorted(g)) if len(g) > 1 else list(g)[0])
            return {"type": x["券種"], "combo": x["組"], "p": x["確率"], "odds": x["オッズ"], "ev": x["期待値"], "hit": hit, "pay": payv}
        hon = [bet(x) for x in (p or {}).get("picks", []) if x["区分"] == "本線"]; myo = [bet(x) for x in (p or {}).get("picks", []) if x["区分"] != "本線"]
        result = None
        if any("fin" in z for z in H):
            top = sorted([z for z in H if "fin" in z], key=lambda z: z["fin"])[:3]
            result = {"top3": [{"u": z["u"], "name": z["name"], "fin": z["fin"], "pop": z.get("pop")} for z in top],
                      "pay": {k: {("-".join(map(str, c)) if isinstance(c, tuple) else str(c)): v for c, v in d.items()} for k, d in pay.get(key, {}).items()}}
        rn = r.rname or {"新": "新馬", "未": "未勝利", "1勝": "1勝クラス", "2勝": "2勝クラス", "3勝": "3勝クラス", "OP": "オープン"}.get(r.cl, "")
        baba = (r.baba_turf if r.td == "芝" else r.baba_dirt) or ""
        races.append({"id": p["race_id"] if p else f"{day}_{r.ba}_{r.R:02d}_{rn}", "key": key, "venue": r.ba, "R": int(r.R), "name": rn, "cl": r.cl or "", "td": r.td,
                      "dist": int(r.dist), "start": f"{r.start[:2]}:{r.start[2:]}" if str(r.start).isdigit() else "", "n": int(sum(1 for z in H if not z["scratched"])),
                      "baba": baba, "odds_time": (f"{p['odds_time'][4:6]}:{p['odds_time'][6:8]}" if p and p.get("odds_time") else otime), "pred": p is not None,
                      "marks": p["marks"] if p else {}, "horses": H, "hon": hon, "myo": myo, "nn": nnd, "result": result, "ana3": ana3,
                      "am": ({"asof": am.get("asof", "")[11:16], "marks": am["marks"], "nn_marks": am["nn_marks"], "ana3": am.get("ana3", [])} if am else None)})
    races.sort(key=lambda z: (z["start"], z["venue"]))

    record = None
    if bets_csv.exists():
        B = pd.read_csv(bets_csv); B["day"] = B.day.astype(str)
        def agg(d):
            g = d.groupby("区分").agg(n=("的中", "size"), hit=("的中", "sum"), pay=("払戻", "sum")).reset_index()
            g["roi"] = (g.pay / (g.n * 100) * 100).round(0); return [{"k": x.区分, "n": int(x.n), "hit": int(x.hit), "roi": float(x.roi)} for x in g.itertuples()]
        core = B[~B.区分.str.contains("人気")]
        record = {"today": agg(core[core.day == day]), "total": agg(core), "days": sorted(core.day.unique().tolist()),
                  "by_day": [{"day": d, "n": int(len(g)), "roi": float(round(g.払戻.sum() / (len(g) * 100) * 100, 0))}
                             for d, g in core[core.区分.isin(["◎単勝", "◎複勝", "本線_ワイド", "本線_馬連", "本線_三連複", "本線_複勝"])].groupby("day")]}

    dd = dt.datetime.strptime(day, "%Y%m%d")
    doc = {"day": day, "label": f"{dd.month}/{dd.day}（{WD[dd.weekday()]}）", "built": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
           "has_pred": any(z["pred"] for z in races), "has_am": any(z["am"] for z in races), "races": races, "record": record}
    json.dump(doc, open(out / f"{day}.json", "w", encoding="utf-8"), ensure_ascii=False)
    idx_f = out / "index.json"; idx = json.loads(idx_f.read_text(encoding="utf-8")) if idx_f.exists() else {}
    days = {d["day"]: d for d in idx.get("days", []) if isinstance(d, dict)}
    days[day] = {"day": day, "label": doc["label"], "venues": sorted({z["venue"] for z in races}), "n": len(races),
                 "pred": doc["has_pred"], "am": doc["has_am"], "result": any(z["result"] for z in races)}
    idx["days"] = sorted(days.values(), key=lambda d: d["day"], reverse=True)
    idx["latest"] = idx["days"][0]["day"]; idx["record"] = record or idx.get("record")
    idx_f.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print("wrote", out / f"{day}.json", len(races), "races;", "pred" if doc["has_pred"] else "entries only", ";", "results" if fin else "no results", "; training", "yes" if tr is not None else "no", "; hist", "yes" if runs is not None else "no")
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("day"); ap.add_argument("--pred-dir"); ap.add_argument("--race"); ap.add_argument("--results")
    ap.add_argument("--training"); ap.add_argument("--bets"); ap.add_argument("--out")
    a = ap.parse_args()
    build(a.day, a.pred_dir, a.race, a.results, a.training, a.bets, a.out)
