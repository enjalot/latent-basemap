"""Frozen scalar/Decimal reference definitions extracted without execution.

Original source: /home/enjalot/code/latent-labs/research/campaigns/basemap-architecture-20261030/tracks/m1-curved-geometry/primitive_qualification.py
Original SHA256: b4bcfd059d9772582294038c552ebb64c1caa38afa0dc49f41d67ef423a267ec
Top-level process resource limits and executable run() are deliberately omitted.
All remaining function/class definitions are byte-for-byte source segments.
"""
import math, struct
from decimal import Decimal, localcontext

class D:
    def __init__(self, x, g=()): self.x, self.g = float(x), tuple(g)
    def cast(self, y): return y if isinstance(y, D) else D(y, (0.,)*len(self.g))
    def __add__(self, y):
        y=self.cast(y); return D(self.x+y.x, [a+b for a,b in zip(self.g,y.g)])
    __radd__=__add__
    def __neg__(self): return D(-self.x, [-a for a in self.g])
    def __sub__(self,y): return self+-self.cast(y)
    def __rsub__(self,y): return self.cast(y)+-self
    def __mul__(self,y):
        y=self.cast(y); return D(self.x*y.x,[a*y.x+self.x*b for a,b in zip(self.g,y.g)])
    __rmul__=__mul__
    def __truediv__(self,y):
        y=self.cast(y); return D(self.x/y.x,[(a-self.x/y.x*b)/y.x for a,b in zip(self.g,y.g)])
    def __rtruediv__(self,y): return self.cast(y)/self
    def __pow__(self,n):
        if n==0: return self.cast(1.)
        return D(self.x**n,[n*self.x**(n-1)*a for a in self.g])

def val(x): return x.x if isinstance(x,D) else x

def unary(x, f, df): return D(f(x.x),[df(x.x)*a for a in x.g]) if isinstance(x,D) else f(x)

def sqrt(x): return unary(x,math.sqrt,lambda y:.5/math.sqrt(y))

def asinh(x): return unary(x,math.asinh,lambda y:1/math.sqrt(1+y*y))

def exp(x): return unary(x,math.exp,math.exp)

def dot(x,y): return sum(a*b for a,b in zip(x,y))

def ca(t):
    # Entire C(t)=cosh(sqrt(t)), A(t)=sinh(sqrt(t))/sqrt(t).
    # Positive-term 25-term polynomials; t in [0,16].
    pc=pa=1.; C=A=1.
    for n in range(1,25):
        pc=pc*t/((2*n-1)*(2*n)); pa=pa*t/((2*n)*(2*n+1))
        C=C+pc; A=A+pa
    return C,A

def divided(t,z):
    # Smooth divided differences, including t=z=0; no subtraction of C/A.
    hp=1.; zp=1.; dc=da=0.; fc=fa=1.
    for n in range(1,25):
        fc=fc/((2*n-1)*(2*n)); fa=fa/((2*n)*(2*n+1))
        dc=dc+fc*hp; da=da+fa*hp
        zp=zp*z; hp=t*hp+zp
    return dc,da

def fq(q):
    # F(q)=asinh(sqrt(q))^2/q; B(q)=d[q F(q)]/dq.
    if val(q)<0: raise ArithmeticError('negative stable squared-distance core')
    if val(q)<1e-4:
        beta=F=1.; coef=power=1.
        for n in range(1,9):
            coef*=-(2*n)/(2*n+1); power=power*q
            beta=beta+coef*power; F=F+coef*power/(n+1)
        return F,beta
    x=sqrt(q); a=asinh(x)
    return a*a/q, a/(x*sqrt(1+q))

def stable_geometry(p,v,c):
    """Returns intrinsic d^2 and PT_{Exp(p)->o} Log_{Exp(p)} Exp(v).

    FP64 begins on raw tangent coordinates before the cap in a native port.
    c=0 is evaluated by the same smooth algorithm, with no curvature division.
    """
    dv=[b-a for a,b in zip(p,v)]
    delta=dot(dv,[a+b for a,b in zip(p,v)])
    t=c*dot(p,p); z=c*dot(v,v)
    Cp,Ap=ca(t); Cv,Av=ca(z); dc,da=divided(t,z)
    ds=[Av*x+c*delta*da*a for x,a in zip(dv,p)]
    time_over_c=delta*dc
    U=dot(ds,ds)-c*time_over_c*time_over_c
    q=c*U/4
    F,beta=fq(q)
    tau=[beta*(x-c*(time_over_c+U/2)*Ap*a/(Cp+1)) for x,a in zip(ds,p)]
    return U*F,tau

def dec_reference(p,v,c):
    with localcontext() as ctx:
        ctx.prec=90
        p=[Decimal.from_float(x) for x in p]; v=[Decimal.from_float(x) for x in v]
        c=Decimal.from_float(c)
        if c==0:
            tau=[y-x for x,y in zip(p,v)]; return float(dot(tau,tau)),list(map(float,tau))
        k=c.sqrt()
        def ambient(a):
            r=dot(a,a).sqrt(); t=k*r; E=t.exp(); inv=1/E
            C=(E+inv)/2; A=(E-inv)/(2*t) if t else Decimal(1)
            return [C/k]+[A*x for x in a]
        P,H=ambient(p),ambient(v)
        inner=lambda x,y:-x[0]*y[0]+dot(x[1:],y[1:])
        alpha=-c*inner(P,H)
        if p==v: return 0.,[0.]*len(p)
        root=(alpha*alpha-1).sqrt(); dist=(alpha+root).ln()/k
        b=(alpha+root).ln()/root
        u=[b*(h-alpha*a) for a,h in zip(P,H)]
        tau=[u[i]-u[0]*k*P[i]/(1+k*P[0]) for i in range(1,len(P))]
        return float(dist*dist),list(map(float,tau))

def jacobian(p,v,c):
    raw=p+v+[c]; n=len(raw)
    args=[D(x,[float(i==j) for j in range(n)]) for i,x in enumerate(raw)]
    d2,tau=stable_geometry(args[:len(p)],args[len(p):-1],args[-1])
    # Tiny fixed nonlinear decoder tests composition, not just raw log identities.
    a=.3+sum((i+1)*.17*x for i,x in enumerate(tau))
    y=a/(1+exp(-a))
    return [d2]+tau+[y]

def f32(x): return struct.unpack('f',struct.pack('f',x))[0]
