import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
for cap in [False,True]:
  m=BF(cap=cap,gf_target=1.02)
  print('cap',cap,{k:round(getattr(m,k),6) for k in ['chi','varpi','Psi','kap','gf','ibar','cf','gu','Lu','cu','Lkink']})
  print(' A2(29): gf<', min(1+m.Psi*m.chi*(m.gam-1), m.gam))
  for name,v in [('full',np.array([m.cf,1.0])),('stag',np.array([m.cu,m.Lu]))]:
    print(' ',name,'T(v)-v=',m.T(v)-v)
    J=m.jac_T(v)-np.eye(2)
    print('   J=',J.round(6),' eig=',np.linalg.eigvals(J))
  sig=m.sig; phi=m.phi; kap=m.kap
  s=m.cf+kap*m.gf; D=m.Psi+phi*s; c=m.cf; g=m.gf
  mm=c*(sig-1)/sig+kap*g
  Ja=np.array([[-c*phi/D, c*((sig-1)*m.Psi-phi*kap*g)/(sig*D)],[1/D,mm/D-1]])
  print('  analytic full J',Ja.round(6))
  a=m.cu*(sig-1)/(sig*m.Lu); b=(m.cu*(sig-1)/(sig*m.Lu)+kap*m.gu/m.Lu)/m.Psi
  print('  analytic stag J',np.array([[0,a],[1/m.Psi,b-1]]).round(6))
