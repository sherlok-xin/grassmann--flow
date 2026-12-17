"""CPU-only identities, unrelated to test selection. No optimizer or checkpoint."""
import json
import numpy as np

def verify_slopes():
    # First entry is the observed label. Distinguish two signs at the same a,b.
    rng=np.random.default_rng(20261217)
    s=np.array([[.5,.375,.125]]*2)
    t=np.array([[.4,.54,.06],[.4,.3,.3]])
    # Use strictly positive three-class examples separately from random seven-class trials.
    def check(p,q):
        a,b=p[:,0:1],q[:,0:1];sn,tn=p[:,1:]/(1-a),q[:,1:]/(1-b)
        g=np.zeros_like(p);g[:,1:]=(1-a)*(sn-tn)
        h=((1-a)**2*sn*(sn-tn)).sum(1)
        z=np.log(p)
        def delta(r):
            shifted=z-r*g
            return shifted[:,0]-np.logaddexp.reduce(shifted,axis=1)-z[:,0]
        diff=(delta(1e-5)-delta(-1e-5))/2e-5
        err=float(np.max(np.abs(diff-h)))
        assert err<2e-9 and np.max(np.abs(g.sum(1)))<1e-13
        assert np.allclose((g*p).sum(1),h,rtol=0,atol=1e-13)
        for step in (.01,.1,1.,10.):
            assert np.all(delta(step)<=step*h+1e-13)
        return h,err
    signs,err=check(s,t)
    assert np.allclose(signs,[-.01875,.03125])
    p=rng.dirichlet(np.ones(7),4096);q=rng.dirichlet(np.ones(7),4096)
    active=p[:,0]>q[:,0]
    _,e=check(p[active],q[active])
    return dict(precision='float64',seed=20261217,random_active=int(active.sum()),
                centered_difference_max_error=max(err,e),example_slopes=signs.tolist())

if __name__=='__main__':print(json.dumps(verify_slopes(),indent=2))
