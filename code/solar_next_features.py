from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import copy
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from solar_ag_kt_clock import features, interval, sha256
from solar_ag_submit import HYPERPARAMETERS
from solar_baseline import SITES, generation_from_cf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "next_features_20261110"
SEEDS = (0, 42)
STARTS = ("2023-07-01", "2024-07-01")
VARIANTS = ("control", "lag", "hour")

def load_data():
    raw = pd.read_csv(ROOT/"solar-britain-train.csv")
    raw["dt"] = pd.to_datetime(raw.datetime_utc, utc=True)
    raw = raw.sort_values("dt").reset_index(drop=True)
    assert raw.dt.is_unique and raw.id.is_unique and len(raw)%2 == 0
    assert (raw.dt.diff().dropna() == pd.Timedelta(minutes=30)).all()
    assert (raw.dt.dt.minute.to_numpy()[::2] == 0).all()
    assert (raw.dt.dt.minute.to_numpy()[1::2] == 30).all()
    return raw

def with_lag(raw, base):
    extra = {f"{n}_raw_ghi_prev":raw[f"{n}_ghi"].shift(2).bfill()
             for n, _, _ in SITES if n != "cardiff"}
    result = pd.concat([base, pd.DataFrame(extra)], axis=1)
    assert result.shape[1] == 170 and result.columns.is_unique
    assert np.isfinite(result.to_numpy()).all()
    return result

def hourly_table(raw, base):
    cap = raw.installed_capacity_mwp.to_numpy()
    assert np.array_equal(cap[::2], cap[1::2])
    hourly = base.groupby(np.arange(len(raw))//2).mean()
    dt = raw.dt.iloc[::2].reset_index(drop=True)
    capacity = cap[::2]
    actual = raw.generation_mw.to_numpy().reshape(-1,2).mean(axis=1)
    return hourly, dt, capacity, actual

def hp(seed):
    params = copy.deepcopy(HYPERPARAMETERS["GBM"][0])
    params["seed"] = seed
    return {"GBM":[params]}

def fit_model(x, dt, cap, actual, cutoff, path, seed, final=False):
    if final:
        tune_start = dt.max()-pd.Timedelta(days=90)
        if len(dt)>1 and dt.diff().dropna().min() == pd.Timedelta(hours=1):
            tune_start = tune_start.ceil("h")
        fit, tune = dt < tune_start, dt >= tune_start
    else:
        tune_start = cutoff-pd.Timedelta(days=90)
        fit = dt < tune_start
        tune = (dt >= tune_start) & (dt < cutoff)
    if (path/"predictor.pkl").exists():
        p = TabularPredictor.load(str(path),verbosity=0)
    else:
        f = x.copy()
        f["cf"], f["weight"] = actual/cap, cap
        print(f"FIT {path.name} seed={seed} fit={fit.sum()} tune={tune.sum()} columns={x.shape[1]}",flush=True)
        p = TabularPredictor(label="cf",problem_type="regression",eval_metric="mean_absolute_error",
                             sample_weight="weight",weight_evaluation=True,path=str(path),
                             verbosity=1,log_to_file=True)
        p.fit(train_data=f.loc[fit],tuning_data=f.loc[tune],time_limit=600,
              hyperparameters=hp(seed),num_bag_folds=0,num_stack_levels=0,
              dynamic_stacking=False,auto_stack=False,refit_full="all",
              set_best_to_refit_full=True,fit_weighted_ensemble=False,num_cpus=8)
    assert "LightGBM_r30_FULL" in p.model_names()
    assert p._trainer.load_model("LightGBM_r30_FULL").params["seed"] == seed
    return p

def distribute(avg_mw, baseline, base_features, capacities):
    pairs = np.asarray(baseline,dtype=np.float64).reshape(-1,2)
    total = pairs.sum(axis=1)
    solar = base_features.ghi_mean.to_numpy().reshape(-1,2)
    fallback = np.divide(solar[:,0],solar.sum(axis=1),out=np.full(len(pairs),.5),where=solar.sum(axis=1)>0)
    share = np.divide(pairs[:,0],total,out=fallback.copy(),where=total>0)
    result = (np.column_stack([share,1-share])*(2*np.asarray(avg_mw))[:,None]).ravel()
    result = np.clip(result,0,np.asarray(capacities))
    return np.where(base_features.dark.to_numpy()>.5,0,result)

def baseline_frame(tag, raw, hold):
    old = pd.read_csv(ROOT/"loss_calibration_20261110"/f"pred_{tag}.csv")
    assert raw.loc[hold,"id"].reset_index(drop=True).equals(old.id)
    assert np.allclose(raw.loc[hold,"generation_mw"],old.actual,rtol=0,atol=1e-8)
    return old

def run_job(job):
    stamp, seed, variant = job
    cutoff = pd.Timestamp(stamp,tz="UTC")
    tag = cutoff.strftime("%Y%m")
    dest = OUT/f"{tag}_{seed}_{variant}.npz"
    if dest.exists():
        print(f"CACHED {dest.name}",flush=True)
        return dest.name
    started = time.monotonic()
    raw = load_data()
    _, base = features(raw)
    hold = (raw.dt >= cutoff) & (raw.dt < cutoff+pd.DateOffset(years=1))
    old = baseline_frame(tag,raw,hold)
    baseline = old.xgb_l1.to_numpy()
    cap, actual = raw.installed_capacity_mwp.to_numpy(), raw.generation_mw.to_numpy()
    if variant == "control" and seed == 0:
        with np.load(ROOT/"loss_calibration_20261110"/f"components_{tag}.npz") as z:
            cf = z["hold"][:,0]
        pred = generation_from_cf(cf,raw.loc[hold],base.loc[hold])
        n_features = 159
    else:
        path = ROOT/"ag_models"/f"next_{variant}_{tag}_s{seed}"
        if variant == "hour":
            x, dt, hcap, hy = hourly_table(raw,base)
            hh = (dt >= cutoff) & (dt < cutoff+pd.DateOffset(years=1))
            p = fit_model(x,dt,hcap,hy,cutoff,path,seed)
            avg = np.clip(p.predict(x.loc[hh]).to_numpy(dtype=np.float64),0,1)*hcap[hh]
            pred = distribute(avg,baseline,base.loc[hold],cap[hold])
        else:
            x = with_lag(raw,base) if variant == "lag" else base
            p = fit_model(x,raw.dt,cap,actual,cutoff,path,seed)
            pred = generation_from_cf(p.predict(x.loc[hold]).to_numpy(dtype=np.float64),raw.loc[hold],base.loc[hold])
        n_features = x.shape[1]
    assert len(pred) == int(hold.sum()) and np.isfinite(pred).all()
    metrics = dict(year=stamp,seed=seed,variant=variant,features=n_features,
                   single_mae=float(np.abs(pred-actual[hold]).mean()),
                   blend25_mae=float(np.abs(.75*baseline+.25*pred-actual[hold]).mean()),
                   baseline_mae=float(np.abs(baseline-actual[hold]).mean()),seconds=time.monotonic()-started)
    np.savez_compressed(dest,pred=pred,metrics=json.dumps(metrics))
    print("RESULT "+json.dumps(metrics),flush=True)
    return dest.name

def combine(baseline,preds,name):
    if name == "baseline":return baseline.copy()
    if name in ("lag100","hour100"):return preds[name[:-3]].copy()
    if name == "joint25":return .5*baseline+.25*preds["lag"]+.25*preds["hour"]
    return .75*baseline+.25*preds[name[:-2]]

def summarize():
    records, rows = [], []
    names = ("baseline","control25","lag25","hour25","joint25","lag100","hour100")
    for stamp in STARTS:
        tag = pd.Timestamp(stamp).strftime("%Y%m")
        old = pd.read_csv(ROOT/"loss_calibration_20261110"/f"pred_{tag}.csv")
        times = pd.to_datetime(old.dt,utc=True)
        baseline, actual = old.xgb_l1.to_numpy(), old.actual.to_numpy()
        preds = {}
        for variant in VARIANTS:
            ps = []
            for seed in SEEDS:
                with np.load(OUT/f"{tag}_{seed}_{variant}.npz",allow_pickle=False) as z:
                    ps.append(z["pred"])
                    records.append(json.loads(str(z["metrics"])))
            preds[variant] = np.mean(ps,axis=0,dtype=np.float64)
        saved = pd.DataFrame(dict(id=old.id,dt=old.dt,actual=actual,baseline=baseline))
        for name in names:
            pred = combine(baseline,preds,name)
            saved[name] = pred
            delta = np.abs(pred-actual)-np.abs(baseline-actual)
            rows.append(dict(year=stamp,candidate=name,mae=float(np.abs(pred-actual).mean()),
                             delta_mae=float(delta.mean()),week_ci=interval(delta,times)))
        saved.to_csv(OUT/f"comparison_predictions_{tag}.csv",index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(records).to_csv(OUT/"per_seed.csv",index=False)
    summary = df.pivot(index="candidate",columns="year",values="mae")
    delta = df.pivot(index="candidate",columns="year",values="delta_mae")
    summary.columns = ["mae_"+c[:7].replace("-","") for c in summary.columns]
    summary["mean_mae"] = summary.mean(axis=1)
    summary["eligible"] = (delta <= 1e-9).all(axis=1)
    summary = summary.sort_values("mean_mae")
    summary.to_csv(OUT/"ranking.csv")
    winner = summary.loc[summary.eligible].iloc[0]
    selection = dict(candidate=winner.name,mean_mae=float(winner.mean_mae),
                     mae_202307=float(winner.mae_202307),mae_202407=float(winner.mae_202407),
                     rule="No deterioration in either annual holdout; lowest equal-year average MAE",
                     two_seed_average=list(SEEDS),fixed_new_weight=.25)
    (OUT/"selection.json").write_text(json.dumps(selection,indent=2))
    print("RANKING\n"+summary.to_string(),flush=True)
    print("SELECTED "+json.dumps(selection),flush=True)
    return selection

def run_screen():
    OUT.mkdir(exist_ok=True)
    previous = OUT/"submission_previous.csv"
    expected = json.loads((ROOT/"loss_calibration_20261110"/"final_result.json").read_text())["candidate_sha256"]
    if not previous.exists():
        assert sha256(ROOT/"submission_best.csv") == expected
        shutil.copyfile(ROOT/"submission_best.csv",previous)
    assert sha256(previous) == expected
    source_files = ("solar_next_features.py","solar_ag_kt_clock.py","solar_ag_submit.py",
                    "solar_baseline.py","solar_phys_try.py","solar-britain-train.csv",
                    "loss_calibration_20261110/pred_202307.csv","loss_calibration_20261110/pred_202407.csv",
                    "loss_calibration_20261110/components_202307.npz","loss_calibration_20261110/components_202407.npz")
    config = dict(seeds=SEEDS,starts=STARTS,variants=VARIANTS,hyperparameters={s:hp(s) for s in SEEDS},
                  reference_sha256=expected,source_sha256={n:sha256(ROOT/n) for n in source_files})
    encoded = json.dumps(config,indent=2)
    manifest = OUT/"manifest.json"
    if manifest.exists():assert manifest.read_text() == encoded,"Run inputs changed"
    else:manifest.write_text(encoded)
    jobs = [(stamp,seed,variant) for stamp in STARTS for variant in VARIANTS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_job,job) for job in jobs]
        for f in as_completed(futures):print("FINISHED "+f.result(),flush=True)
    return summarize()

if __name__ == "__main__":
    run_screen()
