import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

def static_trio_weights(component_cf,target_cf,capacity,prior,tau=.5,regularization=.0003):
    p=np.asarray(component_cf);y=np.asarray(target_cf);prior=np.asarray(prior)
    w=np.asarray(capacity);w=w/w.sum()
    def objective(a):
        s=softmax(np.log(prior)+a);weights=(1-tau)*prior+tau*s
        residual=p@weights-y;smooth=np.sqrt(residual**2+.00025**2)
        value=float(w@smooth+regularization*np.sum(a*a)/3)
        grad_s=tau*np.sum(p*(w*residual/smooth)[:,None],axis=0)
        grad=s*(grad_s-s@grad_s)+2*regularization*a/3
        return value,grad
    opt=minimize(objective,np.zeros(3),jac=True,method='L-BFGS-B',bounds=[(-2,2)]*3,
        options=dict(maxiter=400,ftol=1e-11,gtol=1e-8))
    return (1-tau)*prior+tau*softmax(np.log(prior)+opt.x)

def weighted_median(values,weights):
    order=np.argsort(values);x=np.asarray(values)[order];w=np.asarray(weights)[order]
    return float(x[np.searchsorted(np.cumsum(w),w.sum()/2)])

def hour_offsets(predicted_mw,actual_mw,capacity,hours,dark,shrinkage=500):
    pred=np.asarray(predicted_mw);actual=np.asarray(actual_mw);cap=np.asarray(capacity)
    residual=(pred-actual)/cap;offsets=np.zeros(48)
    for hour in range(24):
        mask=(np.asarray(hours)==hour)&~np.asarray(dark,dtype=bool);n=int(mask.sum())
        offset=weighted_median(residual[mask],cap[mask])*n/(n+shrinkage) if n>=100 else 0.
        offsets[2*hour:2*hour+2]=offset
    return offsets
