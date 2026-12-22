"""保存済み予想（predictions/live/YYYY/YYYYMMDD_*.json）に新モデル（NN）の結果が無い日について、同じ15分前オッズで NN だけ計算して
   "nn" を足す（サイト表示用の後追い。印・買い目・現行モデルの数字は変えない）。使い方: python site/backfill_nn.py YYYYMMDD"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import live_runner, jvdata

day = sys.argv[1]
feats, ra = live_runner.build_live_features(day)
d = ROOT / "predictions" / "live" / day[:4]
for f in sorted(d.glob(f"{day}_*.json")):
    p = json.loads(f.read_text(encoding="utf-8"))
    if p.get("nn"): continue
    try:
        race, res, combos, info, ts15, picks, nn = live_runner.predict_race(day, p["key"], feats, ra, force=True)
    except Exception as e:
        print("skip", p["race_id"], e, flush=True); continue
    if nn is None: continue
    p["nn"] = {"marks": {str(k): v for k, v in nn["marks"].items()},
               "picks": [{"区分": r.区分, "券種": r.券種, "組": [int(x) for x in r.組], "確率": round(float(r.確率), 5), "オッズ": round(float(r.オッズ), 1), "期待値": round(float(r.期待値), 3)} for r in nn["picks"].itertuples()],
               "horses": nn["res"][["umaban", "自前勝率", "最終勝率", "勝率", "3着内率"]].round(4).to_dict("records"), "backfill": True}
    f.write_text(json.dumps(p, ensure_ascii=False, default=str), encoding="utf-8")
    print("nn added", p["race_id"], flush=True)
live_runner.update_site(day)
