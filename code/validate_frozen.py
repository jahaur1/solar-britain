from __future__ import annotations
import argparse,importlib,json,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from reproduce_submission import HERE,digest
from solar_ag_kt_clock import features
from solar_next_features import with_lag
from solar_weather_dynamics import table

def fit_job(job):
    spec,path,workdir,start=job
    raw=pd.read_csv(path);raw['dt']=pd.to_datetime(raw.datetime_utc,utc=True)
    raw=raw.sort_values('dt').reset_index(drop=True)
    cutoff=pd.Timestamp(start,tz='UTC')
    train=raw.dt<cutoff;hold=(raw.dt>=cutoff)&(raw.dt<cutoff+pd.DateOffset(years=1))
    _,base=features(raw)
    x={'base':base,'lag':with_lag(raw,base),'weather':table(raw,base,'abs_change')}[spec['variant']]
    x=x[spec['columns']].astype(spec['dtypes'])
    cap=raw.installed_capacity_mwp[train]
    cls=getattr(importlib.import_module(spec['class_module']),spec['class_name'])
    folder=Path(workdir)/'models'/spec['key']
    if (folder/'model.pkl').exists():model=cls.load(str(folder))
    else:
        model=cls(path=str(folder.parent)+os.sep,name=spec['key'],problem_type='regression',
            eval_metric='mean_absolute_error',hyperparameters=spec['hyperparameters'])
        model.fit(X=x.loc[train],y=raw.generation_mw[train]/cap,
            sample_weight=(cap/cap.mean()).to_numpy(),num_cpus=spec['num_cpus'],num_gpus=0,
            time_limit=None,verbosity=0)
        model.save()
    pred=np.asarray(model.predict(x.loc[hold]),dtype=np.float64)
    np.savez_compressed(Path(workdir)/f"pred_{spec['key']}.npz",cf=pred)
    print('VALIDATION MODEL '+start+' '+spec['key'],flush=True)

def score(fold,path,work):
    raw=pd.read_csv(path);raw['dt']=pd.to_datetime(raw.datetime_utc,utc=True)
    raw=raw.sort_values('dt').reset_index(drop=True)
    cutoff=pd.Timestamp(fold['start'],tz='UTC')
    mask=(raw.dt>=cutoff)&(raw.dt<cutoff+pd.DateOffset(years=1))
    _,base=features(raw);dark=base.dark[mask].to_numpy()>.5
    cap=raw.installed_capacity_mwp[mask].to_numpy();y=raw.generation_mw[mask].to_numpy()
    def mw(cf):return np.where(dark,0,np.clip(cf,0,1)*cap)
    predictions={}
    for s in fold['models']:
        with np.load(work/f"pred_{s['key']}.npz") as z:predictions[s['key']]=z['cf']
    trio=np.column_stack([predictions[k] for k in ('base_lgb','cat','xgb')])
    old=mw(trio@fold['prior_trio_weights']);new=mw(trio@fold['learned_trio_weights'])
    lag=np.mean([mw(predictions[k]) for k in ('lag0','lag42')],axis=0)
    weather=np.mean([mw(predictions[k]) for k in ('weather0','weather42')],axis=0)
    p=.75*old+.125*lag+.125*weather+.75*fold['trio_reweight_fraction']*(new-old)
    slot=(raw.dt[mask].dt.hour*2+raw.dt[mask].dt.minute//30).to_numpy()
    p=np.where(dark,0,np.clip(p-fold['hour_strength']*np.array(fold['hour_offsets'])[slot]*cap,0,cap))
    assert np.isfinite(p).all() and (p>=0).all() and (p<=cap).all()
    err=np.abs(p-y);tail=err>=np.quantile(err,.95)
    result=dict(start=fold['start'],rows=len(y),mae=float(err.mean()),expected_mae=fold['expected_mae'],
        mae_gap=float(err.mean()-fold['expected_mae']),daytime_mae=float(err[~dark].mean()),
        rmse=float(np.sqrt(np.mean((p-y)**2))),bias=float(np.mean(p-y)),
        tail5_error_share=float(err[tail].sum()/err.sum()),max_error_mw=float(err.max()))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--train',required=True)
    p.add_argument('--workdir',default='validation_run');p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();recipe=json.loads((HERE/'frozen_recipe.json').read_text())
    assert digest(args.train)==recipe['expected_train_sha256']
    folds=json.loads((HERE/'frozen_validation.json').read_text())
    root=Path(args.workdir).resolve();root.mkdir(parents=True,exist_ok=True)
    marker=root/'input_manifest.json';manifest=dict(train_sha256=digest(args.train),recipe_sha256=digest(HERE/'frozen_validation.json'))
    if marker.exists():assert json.loads(marker.read_text())==manifest
    else:marker.write_text(json.dumps(manifest,indent=2))
    results=[]
    for fold in folds:
        work=root/fold['tag'];work.mkdir(exist_ok=True)
        assert pd.Timestamp(fold['calibration_history_end'])<pd.Timestamp(fold['start'],tz='UTC')
        jobs=[(s,str(Path(args.train).resolve()),str(work),fold['start']) for s in fold['models']]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(fit_job,j) for j in jobs]):f.result()
        result=score(fold,args.train,work);results.append(result)
        result['matches_report_within_0_001_mw']=abs(result['mae_gap'])<=.001
        (root/'metrics.json').write_text(json.dumps(results,indent=2))
        print('VALIDATION '+json.dumps(result),flush=True)

if __name__=='__main__':main()
