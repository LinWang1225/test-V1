import torch,triton as tr,triton.language as tl
@tr.jit
def _encode(Z,C,T2,T3,T4,N,CAP:tl.constexpr,GROUP:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B);h=i//16384;t=i//128%128;d=i%128;n=tl.load(N);base=(n-1)//128*128
 first=n-1 if R==0 else (n-1)//GROUP*GROUP
 valid=(i<8*128*128)&(base+t>=first)&(base+t<n)
 z=tl.load(Z+i,i<8*128*128,other=0)
 a=(z>tl.load(T2+h*3)).to(tl.int32)+(z>tl.load(T2+h*3+1)).to(tl.int32)+(z>tl.load(T2+h*3+2)).to(tl.int32)
 a=a*2+(z>tl.load(T3+h*4+a)).to(tl.int32);a=a*2+(z>tl.load(T4+h*8+a)).to(tl.int32)
 tl.store(C+(h*CAP+base+t)*128+d,a.to(tl.uint8),valid)
@tr.jit
def _load(C,LUT,D,M,S,LM,LS,t,c,h,n,CAP:tl.constexpr,GROUP:tl.constexpr,NG:tl.constexpr,R:tl.constexpr,SIDE:tl.constexpr):
 valid=t[:,None]<n
 if SIDE==0:off=(h*((CAP+127)//128)+t[:,None]//128)*128+c[None,:]
 else:off=h*CAP+t[:,None]
 b=tl.load(D+off,valid,other=0).to(tl.int32)
 word=tl.load(C+(h*CAP+t[:,None])*128+c[None,:],valid&(b>0),other=0).to(tl.int32)
 z=tl.load(LUT+h*31+(1<<b)-1+(word>>(4-b)),valid,other=0).to(tl.float32)
 mu=tl.load(M+h*128+c);sg=tl.load(S+h*128+c)
 if R==1:sg=sg[None,:]*tl.load(LS+(h*NG+t[:,None]//GROUP)*128+c[None,:],valid,other=1).to(tl.float32);mu=mu[None,:]
 elif R>=2:
  mu=tl.load(LM+(h*NG+t[:,None]//GROUP)*128+c[None,:],valid,other=0).to(tl.float32)
  sg=tl.load(LS+(h*NG+t[:,None]//GROUP)*128+c[None,:],valid,other=1).to(tl.float32)
 else:mu=mu[None,:];sg=sg[None,:]
 return mu+sg*z
@tr.jit
def _score(Q,C,LUT,D,M,S,LM,LS,N,OUT,CAP:tl.constexpr,GROUP:tl.constexpr,NG:tl.constexpr,R:tl.constexpr,SCALE:tl.constexpr,SPLITS:tl.constexpr,B:tl.constexpr):
 qh=tl.program_id(0);split=tl.program_id(1);h=qh//4;n=tl.load(N);span=tl.cdiv(n,128*SPLITS)*128;first=split*span;end=tl.minimum(first+span,n)
 c=tl.arange(0,128);rr=tl.arange(0,B);q=tl.load(Q+qh*128+c)
 for start in range(first,end,B):
  t=start+rr;k=_load(C,LUT,D,M,S,LM,LS,t,c,h,n,CAP,GROUP,NG,R,0)
  score=tl.sum(k*q[None,:],axis=1)*SCALE
  tl.store(OUT+qh*CAP+t,tl.where(t<end,score,-float('inf')),t<CAP)
@tr.jit
def _pv(P,C,LUT,D,M,S,LM,LS,N,PART,CAP:tl.constexpr,GROUP:tl.constexpr,NG:tl.constexpr,R:tl.constexpr,SPLITS:tl.constexpr,B:tl.constexpr):
 qh=tl.program_id(0);split=tl.program_id(1);h=qh//4;n=tl.load(N);span=tl.cdiv(n,128*SPLITS)*128;first=split*span;end=tl.minimum(first+span,n)
 c=tl.arange(0,128);rr=tl.arange(0,B);acc=tl.full((128,),0,tl.float32)
 for start in range(first,end,B):
  t=start+rr;v=_load(C,LUT,D,M,S,LM,LS,t,c,h,n,CAP,GROUP,NG,R,1)
  prob=tl.load(P+qh*CAP+t,t<end,other=0);acc+=tl.sum(v*prob[:,None],axis=0)
 tl.store(PART+(qh*SPLITS+split)*128+c,acc)
def encode(z,code,tree,n,group,r):
 _encode[(tr.cdiv(z.numel(),256),)](z,code,*tree,n,code.shape[1],group,r,256)
def score(q,side,asset,depth,n,scale,out,r):
 _score[(32,8)](q,side['code'],asset['lut'],depth,asset['mu'],asset['sigma'],side['mu'],side['sigma'],n,out,side['code'].shape[1],side['group'],side['sigma'].shape[1],r,scale,8,64,num_warps=4)
 return out

def value(prob,side,asset,depth,n,r):
 part=torch.empty((32,8,128),device=prob.device,dtype=torch.float32)
 _pv[(32,8)](prob,side['code'],asset['lut'],depth,asset['mu'],asset['sigma'],side['mu'],side['sigma'],n,part,side['code'].shape[1],side['group'],side['sigma'].shape[1],r,8,64,num_warps=4)
 return part.sum(1).reshape(8,4,128)
