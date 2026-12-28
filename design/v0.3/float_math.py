"""The coefficients of exp and log in raster/compiler/backend/functions.h: polynomials
through the Chebyshev nodes of the reduced range, computed with 70 digits."""
from decimal import Decimal as D, getcontext
getcontext().prec=70
PI=D('3.14159265358979323846264338327950288419716939937510582097494459230781640628620899')
def cos(x):
    x=x%(2*PI); t=D(1); s=D(1); n=0
    while abs(t)>D(10)**-68: n+=2; t=-t*x*x/(n*(n-1)); s+=t
    return s
def interp(f,a,b,deg):
    n=deg+1
    xs=[(a+b)/2+(b-a)/2*cos(PI*(2*i+1)/(2*n)) for i in range(n)]
    # newton -> monomial
    c=[f(x) for x in xs]
    for j in range(1,n):
        for i in range(n-1,j-1,-1): c[i]=(c[i]-c[i-1])/(xs[i]-xs[i-j])
    p=[D(0)]
    for i in range(n-1,-1,-1):
        q=[D(0)]*(len(p)+1)
        for k,v in enumerate(p): q[k+1]+=v; q[k]-=v*xs[i]
        q[0]+=c[i]; p=q
    return p[:n]
def q_exp(r): # (e^r-1-r)/r^2
    s=D(0); t=D(1)/2; n=2
    while abs(t)>D(10)**-66 or n<4: s+=t; n+=1; t=t*r/n
    return s
def g_log(z): # (atanh(s)*2/s - 2)/z , z=s^2
    s=D(0); t=D(1); k=1
    while abs(t)>D(10)**-66: s+=2*t/(2*k+1); t*=z; k+=1
    return s
L=D(2).ln()
def show(name,p): print(name, ', '.join(float(x).hex() for x in p))
h=L/2*D('1.0001')
show('q of exp, r^0 first:', interp(q_exp,-h,h,8))
m=(D(2).sqrt()-1)/(D(2).sqrt()+1)
show('g of log, w^0 first:', interp(g_log,D(0),m*m*D('1.0001'),7))
