"""Export any Phase 9.5 policy candidate as a compact (<25 KB) standalone sandbox-compatible file."""
from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any

from src.phase7_damage_model import ExactDamageModel
from src.phase7_opponent_model import CANONICAL_POOL, CalibratedOpponentModel
from src.phase9_5_policies import Phase9_5Params
from src.updated_engine import UPDATED_DIR, ensure_updated_imports

_B36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def _b36(n: int, width: int = 2) -> str:
    n = int(n)
    return _B36[n] if width == 1 else (_B36[n // 36] + _B36[n % 36])


def build_standalone_p95_source(policy_name: str, p: Phase9_5Params) -> str:
    ensure_updated_imports()
    from engine.data import is_move_supported, load_all

    data = load_all(UPDATED_DIR / "cynthia_data")
    dm = ExactDamageModel.from_updated_data(data)
    om = CalibratedOpponentModel(dm)

    types_list = sorted({m.move_type for m in dm.moves.values() if m.move_type} | {t for pk in dm.pokemon.values() for t in pk.types if t})
    t_idx = {t: i for i, t in enumerate(types_list)}

    tc_str = "".join(
        f"{_b36(t_idx[atk], 1)}{_b36(t_idx[dfn], 1)}{'0' if f == 0.0 else ('h' if f == 0.5 else '2')}"
        for (atk, dfn), f in sorted(data.type_chart._chart.items())
        if f != 1.0 and atk in t_idx and dfn in t_idx
    )
    special_pool = set(CANONICAL_POOL) | {"giratina-altered"}
    dmg_moves = [
        (mid, m) for mid, m in sorted(dm.moves.items())
        if m.category in ("physical", "special") and (is_move_supported(data.moves[mid]) or mid == "shadow-force")
    ]
    move_idx = {mid: i for i, (mid, _) in enumerate(dmg_moves)}
    mv_str = ";".join(
        f"{mid}:{_b36(t_idx[m.move_type],1)}{'0' if m.category=='physical' else '1'}{_b36(m.power,2)}{_b36(999 if m.accuracy is None else int(m.accuracy),2)}{_b36(m.priority+10,1)}{_b36(m.drain+100,2)}{_b36(m.crit_rate,1)}{_b36(m.min_hits,1)}{_b36(m.max_hits,1)}{_b36(m.pp,2)}"
        for mid, m in dmg_moves
    )
    pk_parts = []
    for ident, raw_p in sorted(data.pokemon.items()):
        if ident not in special_pool and (not raw_p.is_default_form or raw_p.is_legendary or raw_p.is_mythical):
            continue
        cp = dm.pokemon[ident]
        st = cp.stats
        cap = 12 if ident in special_pool else 0
        mv_hex = "".join(_b36(move_idx[mid], 2) for mid in om.get_prior(ident)["pool"][:cap] if mid in move_idx)
        t1 = _b36(t_idx[cp.types[0]], 1)
        t2 = _b36(t_idx[cp.types[1]], 1) if len(cp.types) > 1 and cp.types[1] else "_"
        pk_parts.append(f"{ident}:{t1}{t2}{_b36(st['hp'],2)}{_b36(st['atk'],2)}{_b36(st['def'],2)}{_b36(st['spa'],2)}{_b36(st['spd'],2)}{_b36(st['spe'],2)}{_b36(cp.cost,1)}{mv_hex}")
    pk_str = ";".join(pk_parts)
    payload_b85 = base64.b85encode(zlib.compress(f"{tc_str}\n{pk_str}\n{mv_str}".encode("utf-8"), level=9)).decode("ascii")

    bp = p.base.to_dict()
    rt_keys = (
        "threat_mode", "agg_mix", "risk_aversion", "ko_opp_reward", "ko_own_penalty",
        "opp_hp_weight", "own_hp_weight", "tempo_weight", "priority_weight", "drain_weight",
        "recoil_weight", "pp_low_penalty", "counter_preserve_weight", "endgame_weight",
        "switch_cost", "switch_gain_margin", "sacrifice_bonus", "switch_hysteresis",
    )
    rt = {k: bp[k] for k in rt_keys}
    rt["own_cp"] = [round(x, 6) for x in p.own_crit_probs]
    rt["opp_cp"] = [round(x, 6) for x in p.opp_crit_probs]
    rt["sw"] = bool(p.allow_tactical_switch)
    rt["coa"] = round(float(p.crit_ohko_aversion), 4)
    rt["by"] = bool(p.use_bayes_crit_history)
    rt["bpb"] = round(float(p.bayes_prior_boost), 4)
    rt["bpn"] = round(float(p.bayes_prior_n), 4)
    rt["slab"] = round(float(p.safe_lead_accuracy_bias), 4)

    template = '''"""Standalone sandbox-compatible Phase 9.5 battle policy."""
import base64,math,zlib
POLICY={policy_lit}
P={params_lit}
_TC_S,_PK_S,_MV_S=zlib.decompress(base64.b85decode({blob_lit})).decode("utf-8").split("\\n")
_TC={{(_TC_S[i],_TC_S[i+1]):(0.0 if _TC_S[i+2]=="0" else (0.5 if _TC_S[i+2]=="h" else 2.0)) for i in range(0,len(_TC_S),3)}}
def _d(s):return int(s,36)
_PK={{k:(v[0],v[1],_d(v[2:4]),_d(v[4:6]),_d(v[6:8]),_d(v[8:10]),_d(v[10:12]),_d(v[12:14]),_d(v[14]),tuple(_d(v[i:i+2]) for i in range(15,len(v),2))) for k,v in (x.split(":") for x in _PK_S.split(";"))}}
_MVS=[];_MV={{}}
for _x in _MV_S.split(";"):
 _k,_v=_x.split(":");_ac=_d(_v[4:6])
 _row=(_k,_v[0],int(_v[1]),_d(_v[2:4]),None if _ac==999 else _ac,_d(_v[6])-10,_d(_v[7:9])-100,_d(_v[9]),_d(_v[10]),_d(_v[11]),_d(_v[12:14]))
 _MVS.append(_row);_MV[_k]=_row
_CB=(0.0625,0.125,0.25,1.0/3.0,0.5)
_FX={{"sonic-boom":20,"dragon-rage":40,"seismic-toss":50,"night-shade":50}}
_OH={{"guillotine","horn-drill","fissure","sheer-cold"}}
_MH=((2,0.375),(3,0.375),(4,0.125),(5,0.125))
_RC={{}};_PC={{}}
def _sm(s):s=max(-6,min(6,int(s)));return (2+s)/2.0 if s>=0 else 2.0/(2-s)
def _am(s):s=max(-6,min(6,int(s)));return (3+s)/3.0 if s>=0 else 3.0/(3-s)
def _ef(mt,a,b):
 m=_TC.get((mt,a),1.0)
 if b!="_":m*=_TC.get((mt,b),1.0)
 return m
def _sp(sp,st=None,su=None):
 r=_PK.get(sp);b=r[7] if r else 100;g=(st or {{}}).get("speed",(st or {{}}).get("spe",0))
 e=math.floor(b*_sm(g))
 if su=="paralysis":e=math.floor(e*0.25)
 return max(1,e)
def _tp(sa,pa,sb,pb):
 if pa>pb:return 1.0,0.0
 if pb>pa:return 0.0,1.0
 if sa>sb:return 1.0,0.0
 if sb>sa:return 0.0,1.0
 return 0.5,0.5
def _rl(asp,mid,dsp,ast=None,dst=None,brn=False,crt=False):
 m=_MV.get(mid);ap=_PK.get(asp);dp=_PK.get(dsp)
 if not m or not ap or not dp:return (0,)*16
 c=m[2];ast=ast or {{}};dst=dst or {{}}
 sa=ast.get("attack",ast.get("atk",0)) if c==0 else ast.get("sp_atk",ast.get("spa",0))
 sd=dst.get("defense",dst.get("def",0)) if c==0 else dst.get("sp_def",dst.get("spd",0))
 if crt:
  if sa<0:sa=0
  if sd>0:sd=0
 k=(asp,mid,dsp,sa,sd,bool(brn),bool(crt))
 r=_RC.get(k)
 if r is not None:return r
 ef=_ef(m[1],dp[0],dp[1])
 if ef<=0.0:r=(0,)*16;_RC[k]=r;return r
 if mid in _FX:r=(_FX[mid],)*16;_RC[k]=r;return r
 if mid in _OH:r=(dp[2],)*16;_RC[k]=r;return r
 pw=m[3]
 if pw<=0:r=(0,)*16;_RC[k]=r;return r
 a=math.floor((ap[3] if c==0 else ap[5])*_sm(sa))
 d=max(1,math.floor((dp[4] if c==0 else dp[6])*_sm(sd)))
 s1=math.floor(math.floor(22*pw*a/d)/50)
 if brn and c==0:s1=math.floor(s1*0.5)
 s3=s1+2
 if crt:s3=math.floor(s3*2.0)
 sb=1.5 if m[1] in (ap[0],ap[1]) else 1.0
 r=tuple(math.floor((math.floor(math.floor(s3*x/100)*sb) if sb!=1.0 else math.floor(s3*x/100))*ef) for x in range(85,101))
 _RC[k]=r;return r
def _ea(mid,ast=None,dst=None):
 if mid in _OH:return 0.30
 m=_MV.get(mid)
 if not m or m[4] is None:return 1.0
 g=((ast or {{}}).get("accuracy",(ast or {{}}).get("acc",0)))-((dst or {{}}).get("evasion",(dst or {{}}).get("eva",0)))
 return max(0.0,min(1.0,math.floor(m[4]*_am(g))/100.0))
def _mm(asp,mid,dsp,dhp,ohp,cp,ast=None,dst=None,brn=False):
 m=_MV.get(mid)
 if not m:return (0.0,0.0,0.0,0.0,0.0,0.0,1.0,0,0.0)
 ea=_ea(mid,ast,dst);pri=m[5]
 if mid in _FX or mid in _OH:
  dv=float(_rl(asp,mid,dsp,ast,dst,brn,False)[0])
  kp=ea if dv>=dhp else 0.0
  return (dv*ea,min(dv,float(dhp))*ea,kp,1.0 if (ea>=0.999 and dv>=dhp and dv>0) else 0.0,0.0,0.0,ea,pri,kp)
 dp=_PK.get(dsp);ef=_ef(m[1],dp[0],dp[1]) if dp else 0.0
 if ef<=0.0 or m[3]<=0:return (0.0,0.0,0.0,0.0,0.0,0.0,ea,pri,0.0)
 rn=_rl(asp,mid,dsp,ast,dst,brn,False);rc=_rl(asp,mid,dsp,ast,dst,brn,True)
 pc=cp[min(len(cp)-1,max(0,m[7]))];mn=sum(rn)/16.0;mc=sum(rc)/16.0
 eh=float(m[8]) if (m[9]<=1 or m[8]==m[9]) else 3.0
 avh=(1.0-pc)*mn+pc*mc;hd=((m[8],1.0),) if (m[9]>1 and m[8]==m[9]) else (_MH if m[9]>1 else ((1,1.0),))
 ed=ea*eh*avh;kh=0.0;ch=0.0
 for hc,hp in hd:
  if hc==1:
   kh+=hp*((1.0-pc)*(sum(1 for x in rn if x>=dhp)/16.0)+pc*(sum(1 for x in rc if x>=dhp)/16.0))
   ch+=hp*((1.0-pc)*(sum(min(x,dhp) for x in rn)/16.0)+pc*(sum(min(x,dhp) for x in rc)/16.0))
  else:
   ch+=hp*min(float(dhp),hc*avh)
   if hc*rn[0]>=dhp:kh+=hp
   elif hc*rc[-1]>=dhp:
    ld=hc*rn[0];hd2=hc*rn[-1];fn=1.0 if ld>=dhp else (0.0 if hd2<dhp else (hd2-dhp)/max(1.0,hd2-ld))
    lc=hc*rc[0];hc2=hc*rc[-1];fc=1.0 if lc>=dhp else (0.0 if hc2<dhp else (hc2-dhp)/max(1.0,hc2-lc))
    kh+=hp*((1.0-pc)*fn+pc*fc)
 kp=ea*kh;ec=ea*ch;sko=1.0 if (ea>=0.999 and rn[0]*m[8]>=dhp) else 0.0
 cko=ea*pc*(sum(1 for x in rc if x>=dhp)/16.0 if m[9]<=1 else kh)
 dr=m[6];hl=max(0.0,math.floor(ec*dr/100.0)) if (dr>0 and ec>0) else 0.0
 rl=min(float(ohp),max(1.0,math.floor(ec*abs(dr)/100.0))*ea) if (dr<0 and ec>0) else 0.0
 return (ed,ec,kp,sko,hl,rl,ea,pri,cko)
def _ms(sp,mid):
 pk=_PK.get(sp);m=_MV.get(mid)
 if not pk or not m or m[3]<=0:return 0.0
 ak=pk[3] if m[2]==0 else pk[5];sf=(ak/max(pk[3],pk[5],1))**1.6
 st=1.5 if m[1] in (pk[0],pk[1]) else 1.0;ac=(m[4] if m[4] is not None else 100)/100.0
 ep=40.0 if mid in _FX else m[3]*(3.0 if m[9]>1 and m[8]!=m[9] else float(m[8]))
 pb=1.0+0.12*max(0,m[5]);db=1.0+(0.08 if m[6]>0 else (-0.06 if m[6]<0 else 0.0))
 ppf=1.0 if m[10]>=10 else (0.94 if m[10]>=5 else 0.85)
 return (ep*ac*st*sf*pb*db*ppf)/100.0
def _gp(sp):
 pr=_PC.get(sp)
 if pr is not None:return pr
 r=_PK.get(sp)
 if r and r[9]:pl=[_MVS[i][0] for i in r[9]]
 elif r:pl=[mid for _,mid in sorted(((_ms(sp,row[0]),row[0]) for row in _MVS if row[3]>0),reverse=True)[:12]]
 else:pl=[]
 sc={{mid:_ms(sp,mid) for mid in pl}};hy=[];sn=set()
 def _ad(ms,w):
  if len(ms)<4:return
  fs=frozenset(ms[:4])
  if fs not in sn:sn.add(fs);hy.append((fs,w))
 if len(pl)>=4:
  ch=[];ut=set();rm=list(pl)
  while rm and len(ch)<4:
   bm=max(rm,key=lambda x:sc[x]+(0.35 if _MV[x][1] not in ut else 0.0));rm.remove(bm);ch.append(bm);ut.add(_MV[bm][1])
  _ad(ch,2.2);_ad(pl[:4],1.8)
  _ad(sorted(pl,key=lambda x:(sc[x]*(1.15 if (_MV[x][4] or 100)>=95 else 0.65),x),reverse=True)[:4],1.5)
  _ad(sorted(pl,key=lambda x:((_MV[x][3] or 0)*(1.5 if _MV[x][1] in (r[0],r[1]) else 1.0),sc[x]),reverse=True)[:4],1.4)
  for di in range(min(4,len(ch))):
   for al in pl[4:min(len(pl),10)]:
    if al not in ch:a2=list(ch);a2[di]=al;_ad(a2,0.75*(sc[al]/max(0.1,sc[ch[di]])))
    if len(hy)>=12:break
   if len(hy)>=12:break
 tw=sum(w for _,w in hy) or 1.0;pr=(pl,sc,[(fs,w/tw) for fs,w in hy]);_PC[sp]=pr;return pr
def _ip(sp,kn):
 pl,sc,hy=_gp(sp);rs={{str(m).strip().lower() for m in (kn or []) if m}}
 if len(rs)>=4:return {{m:1.0 for m in rs}}
 mt=[(fs,w) for fs,w in hy if rs.issubset(fs)]
 if mt:
  tot=sum(w for _,w in mt) or 1.0;ps={{}}
  for fs,w in mt:
   nw=w/tot
   for mid in fs:ps[mid]=ps.get(mid,0.0)+nw
  for m in rs:ps[m]=1.0
  return ps
 ps={{m:1.0 for m in rs}};rem=max(0,4-len(rs))
 if rem>0:
  un=[(mid,sc.get(mid,0.1)) for mid in pl if mid not in rs];ts=sum(s for _,s in un) or 1.0
  for mid,s in un:ps[mid]=min(1.0,rem*(s/ts))
 return ps
def _bcp(obs):
 hist=obs.get("battle_history") or [];h=0;c=0;sm=False
 for ev in hist:
  et=ev.get("type")
  if et=="move_used":sm=True
  elif et in ("switch","faint","battle_end","miss"):sm=False
  elif et=="damage" and sm and ev.get("note")!="Struggle recoil" and ev.get("effectiveness",1.0)>0:
   h+=1
   if ev.get("crit"):c+=1
 p0=min(0.5,_CB[0]+P["bpb"]);pp=(c+P["bpn"]*p0)/max(1.0,h+P["bpn"]);dl=max(0.0,min(0.25,pp-_CB[0]))
 return tuple(round(min(1.0,x+dl),6) for x in _CB)
def _adist(osp,kn,ost,osu,tsp,thp,tst,cp):
 ip=_ip(osp,kn)
 if not ip:return [],(0.0,0.0,0.0,0.0,0.0,0.0)
 hp=max(1,int(thp));oslo=_sp(osp,ost,osu)<_sp(tsp,tst,None);es=[];am=P["agg_mix"]
 for mid,pi in ip.items():
  mt=_mm(osp,mid,tsp,hp,100,cp,ost,tst,osu=="burn")
  ef=min(1.0,mt[1]/hp);kp=mt[2];pri=mt[7];ac=mt[6]
  ua=ef+0.55*kp+(0.25 if (oslo and pri>0 and kp>0.3) else 0.0)
  us=ef*(1.0 if ac>=0.90 else 0.80)+0.35*mt[3]-0.08*(mt[5]/100.0)
  es.append([mid,pi,ef,kp,ua,us,mt,0.0])
 ma=max(e[4] for e in es);ms=max(e[5] for e in es)
 wa=[e[1]*math.exp((e[4]-ma)/0.18) for e in es];ws=[e[1]*math.exp((e[5]-ms)/0.18) for e in es]
 sa=sum(wa) or 1.0;ss=sum(ws) or 1.0
 for e,a,s in zip(es,wa,ws):e[7]=am*(a/sa)+(1.0-am)*(s/ss)
 es.sort(key=lambda e:(-e[7],e[0]))
 mtv=sum(e[7]*e[2] for e in es);vr=sum(e[7]*((e[2]-mtv)**2) for e in es)
 ra=min(1.5,mtv+0.65*math.sqrt(max(0.0,vr)));wt=max((e[2] for e in es),default=0.0)
 ek=sum(e[7]*e[3] for e in es);crk=sum(e[7]*e[6][8] for e in es);q85=wt;cum=0.0
 for e in sorted(es,key=lambda e:e[2]):
  cum+=e[7]
  if cum>=0.85:q85=e[2];break
 return es,(mtv,ra,q85,wt,ek,crk)
def _ohp(o):r=_PK.get(str(o.get("species","")).strip().lower());m=r[2] if r else 150;return max(1,round(m*float(o.get("hp_percent",100.0))/100.0))
def _mhp(m):
 r=_PK.get(str(m.get("species","")).strip().lower());mh=int(m.get("max_hp") or (r[2] if r else 100))
 ch=int(m.get("current_hp") if m.get("current_hp") is not None else round(mh*float(m.get("hp_percent",100.0))/100.0))
 return max(0,ch),max(1,mh)
def _sv(m):r=_PK.get(str(m.get("species","")).strip().lower());c=r[8] if r else 5;ch,mh=_mhp(m);return (0.35+0.65*(c/14.0))*(ch/mh)
def _tv(sm):md=P["threat_mode"];return sm[0] if md=="mean" else (sm[2] if md=="upper_q85" else (sm[3] if md=="worst_case" else sm[1]))
def _smv(mon,opp,oe,os,orm,owc):
 sp=str(mon.get("species","")).strip().lower();tsp=str(opp.get("species","")).strip().lower()
 ohp,omx=_mhp(mon);php=_ohp(opp);ost=mon.get("stat_stages") or {{}};pst=opp.get("stat_stages") or {{}}
 osp=_sp(sp,ost,mon.get("status"));psp=_sp(tsp,pst,opp.get("status"));oed=_tv(os);okp=os[4];out=[]
 for idx,mv in enumerate(mon.get("moves") or []):
  pp=int(mv.get("pp") if mv.get("pp") is not None else 1)
  if pp<=0:continue
  mid=str(mv.get("identifier","")).strip().lower();mt=_mm(sp,mid,tsp,php,max(1,ohp),owc,ost,pst,mon.get("status")=="burn")
  pri=mt[7];pf=sum(e[7]*_tp(osp,pri,psp,e[6][7])[0] for e in oe) if oe else _tp(osp,pri,psp,0)[0]
  pex=pf+(1.0-pf)*(1.0-okp);df=mt[1]/max(1,php);kp=mt[2]
  ab=P["slab"]*(1.0-mt[6]) if (orm>=4 or kp<0.70) else 0.0
  sc=(P["opp_hp_weight"]*df*pex+P["ko_opp_reward"]*kp*pex+(pf*kp)*oed*P["own_hp_weight"]
      +P["priority_weight"]*max(0,pri)*(0.25 if osp>psp else 1.0)
      +P["drain_weight"]*(mt[4]/max(1,omx))*pex-P["recoil_weight"]*(mt[5]/max(1,omx))*pex-ab)
  if mt[3]>=1.0 and pf>=0.999:sc+=1.25
  elif mt[3]>=1.0:sc+=0.55
  if pp<=2 and mt[3]<1.0:sc-=P["pp_low_penalty"]
  if orm<=1 and df>0:sc+=P["endgame_weight"]*min(1.0,df)
  out.append((sc,-idx,idx,pf,mt[3]))
 out.sort(reverse=True);return out
def _esw(mon,opp,orm,frc,obs,opc,owc):
 sp=str(mon.get("species","")).strip().lower();ch,mh=_mhp(mon)
 if ch<=0 or mon.get("fainted"):return -9999.0
 osp=str(opp.get("species","")).strip().lower()
 oe,os=_adist(osp,opp.get("known_moves") or [],opp.get("stat_stages"),opp.get("status"),sp,ch,mon.get("stat_stages"),opc)
 et=_tv(os);ek=os[4];cr=os[5]
 if not frc:
  shp=max(0,round(ch*max(0.0,1.0-et)))
  if shp<=0 or ek>=0.70 or (P["coa"]>0 and cr>=0.38):return -5.0-ek-P["coa"]*cr
  sm=dict(mon,current_hp=shp)
 else:sm=mon
 ms=_smv(sm,opp,oe,os,orm,owc);bo=ms[0][0] if ms else 0.0;hf=_mhp(sm)[0]/mh;ov=_sv(mon)
 osp2=_sp(osp,opp.get("stat_stages"),opp.get("status"));msp=_sp(sp,mon.get("stat_stages"),mon.get("status"))
 tmp=P["tempo_weight"] if msp>osp2 else (-0.5*P["tempo_weight"] if msp<osp2 else 0.0)
 pp=P["counter_preserve_weight"]*ov*et if (orm>=3 and et>0.45) else 0.0;cp=0.0
 if not frc:
  hist=obs.get("battle_history") or [];trn=int(obs.get("turn",1))
  rec=[e for e in hist[-18:] if e.get("type")=="switch" and e.get("side")=="a" and (trn-int(e.get("turn",0)))<=3] if hist and trn>1 else []
  cp=P["switch_hysteresis"] if any(str(e.get("pokemon","")).lower()==sp for e in rec) else (P["switch_hysteresis"]*0.6 if len(rec)>=2 else 0.0)
 return (1.0 if frc else 0.55)*bo+P["own_hp_weight"]*hf-(0.85 if frc else 1.25)*et-P["ko_own_penalty"]*ek*(0.6 if frc else 1.3)-P["coa"]*cr*(0.3 if frc else 0.8)+tmp-pp-cp
def _fsw(sws,bnc,opp,orm,obs,opc,owc):
 bi={{b.get("index"):b for b in bnc}};ba=sws[0];bs=-1e9
 for a in sws:
  m=bi.get(a.get("index"))
  if not m or m.get("fainted"):continue
  s=_esw(m,opp,orm,True,obs,opc,owc)
  if s>bs or (s==bs and a["index"]<ba["index"]):bs=s;ba=a
 return ba
def _inner(obs):
 lg=obs.get("legal_actions") or []
 if not lg:return {{"action":"struggle"}}
 ms=[a for a in lg if a.get("action")=="move"];sws=[a for a in lg if a.get("action")=="switch"]
 own=obs.get("active_pokemon") or {{}};opp=obs.get("opponent_active") or {{}};bnc=obs.get("bench") or []
 orm=int(obs.get("opponent_remaining_count",6))
 if P["by"]:owc=opc=_bcp(obs)
 else:owc=tuple(P["own_cp"]);opc=tuple(P["opp_cp"])
 if not ms:return _fsw(sws,bnc,opp,orm,obs,opc,owc) if sws else {{"action":"struggle"}}
 if any(a.get("action")=="struggle" for a in lg):return {{"action":"struggle"}}
 osp=str(own.get("species","")).strip().lower();ohp,omx=_mhp(own)
 oe,os=_adist(str(opp.get("species","")).strip().lower(),opp.get("known_moves") or [],opp.get("stat_stages"),opp.get("status"),osp,max(1,ohp),own.get("stat_stages"),opc)
 sc=_smv(own,opp,oe,os,orm,owc);li={{a["index"] for a in ms}};lsc=[r for r in sc if r[2] in li]
 if not lsc:return ms[0]
 tm=lsc[0];ba={{"action":"move","index":tm[2]}}
 if (not P["sw"]) or not sws or (tm[4]>=1.0 and tm[3]>=0.999):return ba
 ts=_tv(os);ks=os[4];cr=os[5];ov=_sv(own)
 sv=tm[0]+P["own_hp_weight"]*(ohp/omx)-P["own_hp_weight"]*ts*(0.6+0.8*ov)-P["ko_own_penalty"]*ks*ov-P["coa"]*cr*ov
 rpk=_PK.get(osp)
 if (rpk[8] if rpk else 5)<=3 and ks>0.5:sv+=P["sacrifice_bonus"]
 bi={{b.get("index"):b for b in bnc}};bsa=None;bsv=-1e9
 for a in sws:
  m=bi.get(a.get("index"))
  if not m or m.get("fainted"):continue
  adj=_esw(m,opp,orm,False,obs,opc,owc)-P["switch_cost"]
  if adj>bsv or (adj==bsv and a["index"]<bsa["index"]):bsv=adj;bsa=a
 if bsa is not None and bsv>sv+P["switch_gain_margin"] and ts>0.30:return bsa
 return ba
def choose_move(state: dict) -> dict:
 lg=state.get("legal_actions") or []
 try:
  act=_inner(state)
  return act if act in lg else (lg[0] if lg else {{"action":"struggle"}})
 except Exception:
  return lg[0] if lg else {{"action":"struggle"}}
'''
    return template.format(
        policy_lit=json.dumps(policy_name),
        params_lit=json.dumps(rt, separators=(",", ":")),
        blob_lit=json.dumps(payload_b85),
    )


def export_and_verify(path: Path, policy_name: str, p: Phase9_5Params) -> dict[str, Any]:
    ensure_updated_imports()
    from engine.policy import check_policy_file

    src = build_standalone_p95_source(policy_name, p)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(src, encoding="utf-8")
    chk = check_policy_file(path)
    return {"path": str(path), "size_bytes": path.stat().st_size, "ast_ok": bool(chk["valid"]), "ast_msg": "; ".join(chk.get("errors", []))}
