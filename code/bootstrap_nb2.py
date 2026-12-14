#!/usr/bin/env python3
import os, time, warnings, argparse
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('NUMEXPR_NUM_THREADS','1')
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, digamma
from scipy.stats import norm
from multiprocessing import get_context


INPUT=Path(__file__).resolve().parents[1]/'inputs'/'analysis.csv'
OUT=Path(os.environ.get('MPOX_RQ3_OUTPUT', str(Path(__file__).resolve().parents[1]/'results'))); OUT.mkdir(parents=True,exist_ok=True)
B=5000; SEED=20260704; CHUNK=250
MEDS=[
 ('average_word_length','z_average_word_length','Primary'),
 ('lexical_density','z_lexical_density','Primary'),
 ('clauses_per_sentence','z_clauses_per_sentence','Primary'),
 ('flesch_reading_ease','z_flesch_reading_ease','Primary'),
 ('polarity','z_polarity','Primary'),
 ('subjectivity','z_subjectivity','Primary'),
]
METRICS=['a_path','factual_slope_beta','factual_slope_irr','misinformation_slope_beta','misinformation_slope_irr','interaction_beta','interaction_irr','mu00','mu01','mu10','mu11','nie_factual_diff','nie_misinformation_diff','nie_factual_ratio','nie_misinformation_ratio','nde_m0_diff','nde_m1_diff','nde_m0_ratio','nde_m1_ratio','total_diff','total_ratio','alpha_nb2','mediator_residual_variance']

# ---------- estimation ----------
def nll_grad(theta,y,X):
    b=theta[:-1]; q=theta[-1]; r=np.exp(-q); mu=np.exp(np.clip(X@b,-30,30))
    ll=gammaln(y+r)-gammaln(r)-gammaln(y+1)+r*(np.log(r)-np.log(r+mu))+y*(np.log(mu)-np.log(r+mu))
    se=r*(y-mu)/(r+mu); gb=-(X.T@se)
    dr=digamma(y+r)-digamma(r)+np.log(r)+1-np.log(r+mu)-(r+y)/(r+mu)
    gq=-np.sum(-r*dr)
    return -ll.sum(),np.r_[gb,gq]

def obs_scores(theta,y,X):
    b=theta[:-1]; q=theta[-1]; r=np.exp(-q); mu=np.exp(np.clip(X@b,-30,30))
    se=r*(y-mu)/(r+mu); sb=X*se[:,None]
    dr=digamma(y+r)-digamma(r)+np.log(r)+1-np.log(r+mu)-(r+y)/(r+mu)
    sq=-r*dr
    return np.column_stack([sb,sq])

def num_hessian(theta,y,X):
    p=len(theta); H=np.empty((p,p))
    for j in range(p):
        h=1e-5*(1+abs(theta[j])); tp=theta.copy(); tm=theta.copy(); tp[j]+=h; tm[j]-=h
        H[:,j]=(nll_grad(tp,y,X)[1]-nll_grad(tm,y,X)[1])/(2*h)
    return (H+H.T)/2

def fit_nb2(y,X):
    init=np.r_[np.linalg.lstsq(X,np.log(y+.5),rcond=None)[0],np.log(5.)]
    res=minimize(lambda th:nll_grad(th,y,X),init,jac=True,method='L-BFGS-B',bounds=[(None,None)]*X.shape[1]+[(-8,8)],options={'maxiter':450,'ftol':1e-11,'gtol':1e-7,'maxls':50})
    if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x).all(): raise RuntimeError(res.message)
    return res

def point_estim(a,s2,theta,C):
    b=theta[:-1]; q=theta[-1]
    m0=a[0]+C@a[2:]; m1=m0+a[1]
    base0=b[0]+C@b[4:]; base1=b[0]+b[1]+C@b[4:]
    s0=b[2]; s1=b[2]+b[3]
    def av(base,s,m): return float(np.exp(np.clip(base+s*m+.5*s*s*s2,-30,30)).mean())
    mu00=av(base0,s0,m0); mu01=av(base0,s0,m1); mu10=av(base1,s1,m0); mu11=av(base1,s1,m1)
    return np.array([a[1],s0,np.exp(s0),s1,np.exp(s1),b[3],np.exp(b[3]),mu00,mu01,mu10,mu11,mu01-mu00,mu11-mu10,mu01/mu00,mu11/mu10,mu10-mu00,mu11-mu01,mu10/mu00,mu11/mu01,mu11-mu00,mu11/mu00,np.exp(q),s2])

def bc(x,e):
    p=(np.sum(x<e)+.5*np.sum(x==e))/len(x); p=np.clip(p,1/(2*len(x)),1-1/(2*len(x)))
    z0=norm.ppf(p); ql=norm.cdf(2*z0+norm.ppf(.025)); qh=norm.cdf(2*z0+norm.ppf(.975))
    return float(np.quantile(x,ql)),float(np.quantile(x,qh)),float(z0)

def empirical_p_two_sided(x, null=0.0):
    # plus-one finite-sample correction; bootstrap distribution interpreted as empirical uncertainty distribution
    n=len(x)
    p_lo=(np.sum(x <= null)+1)/(n+1)
    p_hi=(np.sum(x >= null)+1)/(n+1)
    return float(min(1.0,2*min(p_lo,p_hi)))

def bh(pvals):
    p=np.asarray(pvals,float); n=len(p); order=np.argsort(p); ranked=p[order]
    adj=np.minimum.accumulate((ranked*n/np.arange(1,n+1))[::-1])[::-1]
    adj=np.minimum(adj,1.0); out=np.empty(n); out[order]=adj; return out

# ---------- data ----------
df=pd.read_csv(INPUT)
if os.environ.get('MPOX_VARIANT')=='larger_density':
    v=pd.read_csv(INPUT.parent/'larger_lexical.csv').set_index('number').loc[df.number]
    df['lexical_density']=v.lexical_density.to_numpy()
    df['z_lexical_density']=v.z_lexical_density.to_numpy()
df['cd']=pd.to_datetime(df['created_at']); df['ud']=pd.to_datetime(df['user created at'])
df['age']=(df['cd']-df['ud']).dt.total_seconds()/86400
assert (df['age']>=0).all()
df['zage']=(df['age']-df['age'].mean())/df['age'].std(ddof=0)
df['ver']=df['user is verified'].astype(int); df['date']=df['cd'].dt.strftime('%Y-%m-%d')
dum=pd.get_dummies(df['date'],prefix='date',drop_first=True,dtype=float)
T=df['information_type'].to_numpy(float)
C=np.column_stack([df['log_followers'].to_numpy(float),df['zage'].to_numpy(float),df['ver'].to_numpy(float),dum.to_numpy(float)])
Xm=np.column_stack([np.ones(len(df)),T,C])
M=[df[c].to_numpy(float) for _,c,_ in MEDS]
CLUSTER=os.environ.get('MPOX_CLUSTER','account_proxy_id')
clusters=df[CLUSTER].astype(str).to_numpy(); uniq,inv=np.unique(clusters,return_inverse=True); G=len(uniq); n=len(df)
counts=np.random.default_rng(SEED).multinomial(G,np.full(G,1/G),size=B).astype(np.int16)

# globals for fork workers
CURRENT_OUTCOME=None; Y=None

def run_one(j):
    t0=time.time(); name,col,role=MEDS[j]; med=M[j]; y=Y
    a=np.linalg.lstsq(Xm,med,rcond=None)[0]; resid=med-Xm@a; s2=float(np.mean(resid**2))
    Xy=np.column_stack([np.ones(n),T,med,T*med,C]); fit=fit_nb2(y,Xy); theta=fit.x
    Hinv=np.linalg.pinv(num_hessian(theta,y,Xy)); scores=obs_scores(theta,y,Xy)
    cl_scores=np.zeros((G,scores.shape[1])); np.add.at(cl_scores,inv,scores)
    Hainv=np.linalg.pinv(Xm.T@Xm); sca=Xm*resid[:,None]; cl_sca=np.zeros((G,sca.shape[1])); np.add.at(cl_sca,inv,sca)
    point=point_estim(a,s2,theta,C); boot=np.empty((B,len(METRICS)))
    for st in range(0,B,CHUNK):
        en=min(B,st+CHUNK); W=counts[st:en].astype(float); rw=W[:,inv]; den=rw.sum(1)
        astar=a[None,:]+(W@cl_sca)@Hainv.T; thstar=theta[None,:]+(W@cl_scores)@Hinv.T
        pred=astar@Xm.T; rr=med[None,:]-pred; s2s=np.sum(rw*rr*rr,1)/den
        b=thstar[:,:-1]; q=thstar[:,-1]; out=np.empty((en-st,len(METRICS)))
        out[:,0]=astar[:,1]; out[:,1]=b[:,2]; out[:,2]=np.exp(np.clip(b[:,2],-30,30)); out[:,3]=b[:,2]+b[:,3]; out[:,4]=np.exp(np.clip(out[:,3],-30,30)); out[:,5]=b[:,3]; out[:,6]=np.exp(np.clip(b[:,3],-30,30)); out[:,21]=np.exp(np.clip(q,-8,8)); out[:,22]=s2s
        a0=astar[:,0]; at=astar[:,1]; ac=astar[:,2:]; bctrl=b[:,4:]
        mc0=bctrl+b[:,2,None]*ac; mc1=bctrl+(b[:,2]+b[:,3])[:,None]*ac
        c00=b[:,0]+b[:,2]*a0+.5*b[:,2]**2*s2s; c01=b[:,0]+b[:,2]*(a0+at)+.5*b[:,2]**2*s2s
        c10=b[:,0]+b[:,1]+(b[:,2]+b[:,3])*a0+.5*(b[:,2]+b[:,3])**2*s2s
        c11=b[:,0]+b[:,1]+(b[:,2]+b[:,3])*(a0+at)+.5*(b[:,2]+b[:,3])**2*s2s
        def wm(cc,co):
            vv=np.exp(np.clip(cc[:,None]+co@C.T,-30,30)); return np.sum(rw*vv,1)/den
        mu00=wm(c00,mc0); mu01=wm(c01,mc0); mu10=wm(c10,mc1); mu11=wm(c11,mc1)
        out[:,7]=mu00; out[:,8]=mu01; out[:,9]=mu10; out[:,10]=mu11
        out[:,11]=mu01-mu00; out[:,12]=mu11-mu10; out[:,13]=mu01/mu00; out[:,14]=mu11/mu10
        out[:,15]=mu10-mu00; out[:,16]=mu11-mu01; out[:,17]=mu10/mu00; out[:,18]=mu11/mu01
        out[:,19]=mu11-mu00; out[:,20]=mu11/mu00
        boot[st:en]=out
    row={'outcome':CURRENT_OUTCOME,'mediator':name,'role':role,'n':n,'clusters':G,'bootstrap_resamples':B,'bootstrap_method':'one-step linearized cluster bootstrap: '+CLUSTER,'seconds':time.time()-t0}
    for k,m in enumerate(METRICS):
        lo,hi,z0=bc(boot[:,k],point[k]); row[m+'_estimate']=point[k]; row[m+'_ci_low']=lo; row[m+'_ci_high']=hi; row[m+'_bc_z0']=z0
    row['nie_factual_empirical_p']=empirical_p_two_sided(boot[:,METRICS.index('nie_factual_diff')])
    row['nie_misinformation_empirical_p']=empirical_p_two_sided(boot[:,METRICS.index('nie_misinformation_diff')])
    np.savez_compressed(OUT/f'bootstrap_{CURRENT_OUTCOME}_{name}.npz',boot=boot,point=point,metrics=np.array(METRICS))
    pd.DataFrame([row]).to_csv(OUT/f'summary_{CURRENT_OUTCOME}_{name}.csv',index=False)
    return {'outcome':CURRENT_OUTCOME,'mediator':name,'seconds':row['seconds']}

