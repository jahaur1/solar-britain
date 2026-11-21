from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from solar_ag_kt_clock import features, interval, sha256
from solar_baseline import SITES, generation_from_cf
from solar_next_features import fit_model, hp, load_data, with_lag

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"weather_dynamics_20261110"
YEARS=("202307","202407")
SEEDS=(0,42)
GROUPS={
    "abs_change":["site_kt_abs_change_mean"],
    "dispersion":["site_kt_change_std"],
    "curvature":["site_kt_curvature_mean"],
    "all3":["site_kt_abs_change_mean","site_kt_change_std","site_kt_curvature_mean"],
}

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str),encoding="utf-8")

def cutoff_for(tag):
    return pd.Timestamp(f"{tag[:4]}-{tag[4:]}-01",tz="UTC")

def dynamics(raw):
    names=[n for n,_,_ in SITES if n!="cardiff"]
    ghi=raw[[f"{n}_ghi" for n in names]].to_numpy(dtype=np.float64)
    clear=raw[[f"{n}_clearsky" for n in names]].to_numpy(dtype=np.float64)
    k=pd.DataFrame(np.divide(ghi,clear,out=np.zeros_like(ghi),where=clear>20),index=raw.index)
    previous=k.shift(2).bfill()
    following=k.shift(-2).ffill()
    change=k-previous
    result=pd.DataFrame({
        "site_kt_abs_change_mean":change.abs().mean(axis=1),
        "site_kt_change_std":change.std(axis=1,ddof=0),
        "site_kt_curvature_mean":(2*k-previous-following).abs().mean(axis=1),
    },index=raw.index)
    assert result.shape==(len(raw),3) and np.isfinite(result.to_numpy()).all()
    assert (result.to_numpy()>=0).all()
    return result

def table(raw,base,variant):
    x=with_lag(raw,base)
    result=pd.concat([x,dynamics(raw)[GROUPS[variant]]],axis=1)
    assert result.shape[1]==170+len(GROUPS[variant]) and result.columns.is_unique
    return result

def init_manifest():
    OUT.mkdir(exist_ok=True)
    old=OUT/"submission_previous.csv"
    best=json.loads((ROOT/"current_best.json").read_text())
    if not old.exists():shutil.copyfile(ROOT/"submission_best.csv",old)
    config=dict(groups=GROUPS,seeds=SEEDS,years=YEARS,hyperparameters={s:hp(s) for s in SEEDS},
                clear_threshold=20,independent_sites=11,early_stop_days=90,workers=2,
                primary="current + 0.125*(new lag two-seed average - old lag two-seed average)",
                diagnostic="replace the entire 25% lag block",
                rule="No deterioration in either annual reporting set; lowest equal-year mean among primary candidates",
                baseline=best,baseline_sha256=sha256(old),
                hashes={n:sha256(ROOT/n) for n in ("solar_weather_dynamics.py","solar_next_features.py",
                    "solar_ag_kt_clock.py","solar_ag_submit.py","solar_baseline.py","solar_phys_try.py",
                    "solar-britain-train.csv","solar-britain-test.csv")})
    config=json.loads(json.dumps(config))
    path=OUT/"manifest.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==config,"Run inputs changed"
    else:write_json(path,config)
    assert sha256(old)==best["sha256"]

def job(args):
    tag,variant,seed=args
    dest=OUT/f"component_{tag}_{variant}_s{seed}.npz"
    if dest.exists():
        print(f"CACHED {dest.name}",flush=True)
        return dest.name
    started=time.monotonic()
    raw=load_data()
    _,base=features(raw)
    x=table(raw,base,variant)
    cutoff=cutoff_for(tag)
    cap,y=raw.installed_capacity_mwp.to_numpy(),raw.generation_mw.to_numpy()
    path=ROOT/"ag_models"/f"weather3_{tag}_{variant}_s{seed}"
    predictor=fit_model(x,raw.dt,cap,y,cutoff,path,seed)
    model=predictor._trainer.load_model("LightGBM_r30_FULL")
    if tag=="202507":
        test=pd.read_csv(ROOT/"solar-britain-test.csv")
        test["dt"]=pd.to_datetime(test.datetime_utc,utc=True)
        ordered=test.sort_values("dt").reset_index(drop=True)
        assert raw.dt.max()+pd.Timedelta(minutes=30)==ordered.dt.min()
        context=pd.concat([raw.iloc[-6:],ordered],ignore_index=True)
        _,cb=features(context)
        tx=table(context,cb,variant).iloc[6:].reset_index(drop=True)
        bb=cb.iloc[6:].reset_index(drop=True)
        rr=ordered
    else:
        hold=(raw.dt>=cutoff)&(raw.dt<cutoff+pd.DateOffset(years=1))
        rr,bb,tx=raw.loc[hold],base.loc[hold],x.loc[hold]
    assert tx.columns.equals(x.columns)
    pred=generation_from_cf(predictor.predict(tx).to_numpy(dtype=np.float64),rr,bb)
    assert np.isfinite(pred).all() and (pred>=0).all()
    assert (pred<=rr.installed_capacity_mwp.to_numpy()).all()
    record=dict(tag=tag,variant=variant,seed=seed,columns=x.shape[1],effective_columns=len(model.features),
                rounds=model.params_trained,seconds=time.monotonic()-started,
                train_before=str(cutoff),inner_start=str(cutoff-pd.Timedelta(days=90)),
                path=str(path),feature_gain=dict(zip(model.model.feature_name(),model.model.feature_importance(importance_type="gain").tolist())))
    if tag!="202507":record["mae"]=float(np.abs(pred-rr.generation_mw.to_numpy()).mean())
    np.savez_compressed(dest,pred=pred,ids=np.asarray(rr.id.tolist(),dtype="U"))
    write_json(OUT/f"component_{tag}_{variant}_s{seed}.json",record)
    print("COMPONENT "+json.dumps({k:v for k,v in record.items() if k!="feature_gain"}),flush=True)
    return dest.name

def summarize():
    rows=[]
    seed_rows=[]
    slice_rows=[]
    for tag in YEARS:
        f=pd.read_csv(ROOT/"next_features_20261110"/f"comparison_predictions_{tag}.csv")
        times=pd.to_datetime(f.dt,utc=True)
        y=f.actual.to_numpy()
        current=f.lag25.to_numpy()
        old=[]
        for seed in SEEDS:
            with np.load(ROOT/"next_features_20261110"/f"{tag}_{seed}_lag.npz") as z:old.append(z["pred"])
        old_avg=np.mean(old,axis=0)
        assert np.max(np.abs(current-(.75*f.baseline.to_numpy()+.25*old_avg)))<1e-8
        saved=f[["id","dt","actual"]].copy()
        saved["current"]=current
        predictions={"current":current}
        for variant in GROUPS:
            new=[]
            for i,seed in enumerate(SEEDS):
                with np.load(OUT/f"component_{tag}_{variant}_s{seed}.npz") as z:
                    assert np.array_equal(z["ids"],f.id.to_numpy())
                    new.append(z["pred"])
                base_seed=.75*f.baseline.to_numpy()+.25*old[i]
                updated_seed=base_seed+.125*(new[-1]-old[i])
                seed_rows.append(dict(year=tag,variant=variant,seed=seed,
                    standalone_mae=float(np.abs(new[-1]-y).mean()),
                    standalone_delta=float((np.abs(new[-1]-y)-np.abs(old[i]-y)).mean()),
                    primary_delta=float((np.abs(updated_seed-y)-np.abs(base_seed-y)).mean())))
            avg=np.mean(new,axis=0)
            predictions[variant]=current+.125*(avg-old_avg)
            predictions[variant+"_replace"]=current+.25*(avg-old_avg)
        original_err=np.abs(current-y)
        tail=original_err>=np.quantile(original_err,.95)
        for name,p in predictions.items():
            saved[name]=p
            err=np.abs(p-y)
            delta=err-original_err
            rows.append(dict(year=tag,candidate=name,mae=float(err.mean()),delta_mae=float(delta.mean()),
                             primary=not name.endswith("_replace"),week_ci=interval(delta,times),
                             baseline_tail_mae=float(err[tail].mean()),tail_delta=float(delta[tail].mean()),
                             above_old_tail_threshold=int((err>=np.quantile(original_err,.95)).sum())))
            for month in range(1,13):
                mask=times.dt.month==month
                slice_rows.append(dict(year=tag,candidate=name,month=month,mae=float(err[mask].mean()),delta=float(delta[mask].mean())))
        saved.to_csv(OUT/f"predictions_{tag}.csv",index=False)
    comparison=pd.DataFrame(rows)
    comparison.to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(seed_rows).to_csv(OUT/"per_seed.csv",index=False)
    pd.DataFrame(slice_rows).to_csv(OUT/"monthly.csv",index=False)
    ranking=comparison.pivot(index="candidate",columns="year",values="mae")
    ranking["mean_mae"]=ranking.mean(axis=1)
    ranking["primary"]=[not s.endswith("_replace") for s in ranking.index]
    ranking["both_years_improve"]=(ranking[list(YEARS)]<=ranking.loc["current",list(YEARS)]+1e-9).all(axis=1)
    ranking=ranking.sort_values("mean_mae")
    ranking.to_csv(OUT/"ranking.csv")
    allowed=ranking.loc[ranking.primary&ranking.both_years_improve]
    selected=allowed.index[0]
    if ranking.loc[selected,"mean_mae"]>=ranking.loc["current","mean_mae"]-1e-8:selected="current"
    selection=dict(candidate=selected,mean_mae=float(ranking.loc[selected,"mean_mae"]),
                   validation_mae={tag:float(ranking.loc[selected,tag]) for tag in YEARS},
                   rule="Fixed half replacement; improve in both annual sets; minimum equal-year average",
                   limitation="Weather signals and annual sets were explored previously; exploratory validation, not an independent final test.")
    write_json(OUT/"selection.json",selection)
    print("RANKING\n"+ranking.to_string(),flush=True)
    print("SELECTED "+json.dumps(selection),flush=True)

def verify():
    checks={}
    raw=load_data()
    _,base=features(raw)
    changed=raw.copy()
    changed["generation_mw"]=-999.
    changed["installed_capacity_mwp"]=1.
    assert np.array_equal(dynamics(raw).to_numpy(),dynamics(changed).to_numpy())
    for tag in YEARS:
        f=pd.read_csv(OUT/f"predictions_{tag}.csv")
        index=raw.set_index("id").index.get_indexer(f.id)
        assert (index>=0).all() and f.id.is_unique
        assert np.allclose(raw.generation_mw.iloc[index],f.actual,atol=1e-9,rtol=0)
        for name in ["current"]+list(GROUPS):
            assert np.isfinite(f[name]).all() and (f[name]>=0).all()
            assert (f[name].to_numpy()<=raw.installed_capacity_mwp.iloc[index].to_numpy()+1e-8).all()
            assert (f[name].to_numpy()[base.dark.iloc[index].to_numpy()>.5]==0).all()
        checks[tag]=dict(rows=len(f),ids_unique=True,targets_match=True,predictions_valid=True)
    write_json(OUT/"verification.json",dict(new_features_independent_of_labels_and_capacity=True,annual=checks))

def promote():
    selected=json.loads((OUT/"selection.json").read_text())
    variant=selected["candidate"]
    manifest=json.loads((OUT/"manifest.json").read_text(encoding="utf-8"))
    previous_sha=manifest["baseline_sha256"]
    assert sha256(OUT/"submission_previous.csv")==previous_sha
    result=dict(promoted=False,candidate=variant,selection=selected,previous_sha256=previous_sha,
                file=str(ROOT/"submission_best.csv"))
    if variant=="current":
        assert sha256(ROOT/"submission_best.csv")==previous_sha
        result["candidate_sha256"]=previous_sha
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for f in as_completed([pool.submit(job,("202507",variant,s)) for s in SEEDS]):print("FINAL "+f.result(),flush=True)
        test=pd.read_csv(ROOT/"solar-britain-test.csv")
        test["dt"]=pd.to_datetime(test.datetime_utc,utc=True)
        ordered=test.sort_values("dt").reset_index(drop=True)
        current=pd.read_csv(OUT/"submission_previous.csv").set_index("id").generation_mw.reindex(ordered.id).to_numpy()
        old=[]
        new=[]
        for seed in SEEDS:
            with np.load(ROOT/"next_features_20261110"/f"test_lag_s{seed}.npz") as z:
                assert np.array_equal(z["ids"],ordered.id)
                old.append(z["pred"])
            with np.load(OUT/f"component_202507_{variant}_s{seed}.npz") as z:
                assert np.array_equal(z["ids"],ordered.id)
                new.append(z["pred"])
        pred=current+.125*(np.mean(new,axis=0)-np.mean(old,axis=0))
        raw=load_data()
        context=pd.concat([raw.iloc[-6:],ordered],ignore_index=True)
        _,cb=features(context)
        dark=cb.dark.iloc[6:].to_numpy()>.5
        pred=np.where(dark,0,np.clip(pred,0,ordered.installed_capacity_mwp.to_numpy()))
        replay=[]
        for seed in SEEDS:
            p=TabularPredictor.load(str(ROOT/"ag_models"/f"weather3_202507_{variant}_s{seed}"),verbosity=0)
            tx=table(context,cb,variant).iloc[6:].reset_index(drop=True)
            replay.append(generation_from_cf(p.predict(tx).to_numpy(dtype=np.float64),ordered,cb.iloc[6:]))
        gap=float(np.max(np.abs(np.mean(replay,axis=0)-np.mean(new,axis=0))))
        assert gap<1e-8
        by_id=pd.Series(pred,index=ordered.id).reindex(test.id).to_numpy()
        submission=pd.DataFrame(dict(id=test.id,generation_mw=np.round(by_id,4)))
        sample=pd.read_csv(ROOT/"solar-britain-sample_submission.csv")
        assert submission.shape==(17520,2) and submission.id.equals(sample.id) and submission.id.is_unique
        assert np.isfinite(submission.generation_mw).all() and (submission.generation_mw>=0).all()
        assert (submission.generation_mw<=test.installed_capacity_mwp+1e-4).all()
        path=ROOT/"submission_best_weather_v3.csv"
        submission.to_csv(path,index=False)
        candidate_sha=sha256(path)
        assert sha256(ROOT/"submission_best.csv")==previous_sha
        shutil.copyfile(path,ROOT/"submission_best.csv")
        best=dict(file=str(ROOT/"submission_best.csv"),versioned_file=str(path),sha256=candidate_sha,
                  validation_mae=selected["validation_mae"],mean_mae=selected["mean_mae"],
                  recipe=f"current + 0.125*({variant} lag two-seed average - prior lag two-seed average)",
                  provenance="weather_dynamics_20261110/final_result.json",previous_sha256=previous_sha)
        write_json(ROOT/"current_best.json",best)
        result.update(promoted=True,candidate_sha256=candidate_sha,versioned_file=str(path),rows=len(submission),
                      mean_abs_change=float(np.abs(pred-current).mean()),reload_max_gap=gap)
    write_json(OUT/"final_result.json",result)
    print("FINAL RESULT "+json.dumps(result),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["screen","finish"])
    args=parser.parse_args()
    if args.mode=="screen":
        init_manifest()
        jobs=[(tag,variant,seed) for tag in YEARS for variant in GROUPS for seed in SEEDS]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for f in as_completed([pool.submit(job,item) for item in jobs]):print("FINISHED "+f.result(),flush=True)
        summarize()
    else:
        verify()
        promote()

if __name__=="__main__":main()
