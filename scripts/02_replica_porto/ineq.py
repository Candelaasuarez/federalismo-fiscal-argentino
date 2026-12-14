import numpy as np
def conc(x, order, w=None):
    """Concentration coefficient of x (per capita) ordering units by `order`; w = weights (pop). Unweighted: w=1.
    Lorenz-area formula on cumulative weight share vs cumulative share of x*w."""
    x=np.asarray(x,float); order=np.asarray(order,float)
    w=np.ones_like(x) if w is None else np.asarray(w,float)
    idx=np.argsort(order,kind='stable'); x=x[idx]; w=w[idx]
    p=np.concatenate([[0],np.cumsum(w)/w.sum()]); L=np.concatenate([[0],np.cumsum(x*w)/(x*w).sum()])
    return 1-np.sum((p[1:]-p[:-1])*(L[1:]+L[:-1]))
def gini(x,w=None): return conc(x,x,w)
def gini_md(x):
    x=np.asarray(x,float); n=len(x); return np.abs(x[:,None]-x[None,:]).sum()/(2*n*n*x.mean())
def cv(x): x=np.asarray(x,float); return x.std(ddof=1)/x.mean()
