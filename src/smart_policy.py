"""Observation-only research policies for the public Cynthia battle engine.

No Battle object, seed, opponent bench, or unrevealed move is retained/read.
V3 deliberately aliases V2 until a measured case justifies search.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any
from src.phase4_common import DATA
from engine.baseline_policy import choose_move as v0
from engine.damage import calculate_damage, is_ohko_move
from engine.stats import calc_stats
from engine.data import is_move_supported

@dataclass(frozen=True)
class PolicyParams:
    damage: float = 1.0
    ko_bonus: float = 0.45
    survival: float = 0.75
    accuracy: float = 0.20
    priority: float = 0.08
    recoil: float = 0.7
    drain: float = 0.4
    switch_gain: float = 0.85
    switch_risk: float = 1.0
    switch_cost: float = 0.045
    preserve_counter: float = 0.12
    sacrifice_penalty: float = 0.18
    lookahead_depth: int = 0
    candidate_action_limit: int = 4

def _damages(species: str, move_id: str, target_species: str, a_stages=None, d_stages=None, burned=False):
    a, d, m = DATA.pokemon.get(species), DATA.pokemon.get(target_species), DATA.moves.get(move_id)
    if not a or not d or not m or m.category == "status": return [0]*16
    if is_ohko_move(m): return [calc_stats(d)["hp"]]*16
    return [calculate_damage(a,d,m,DATA.type_chart,attacker_stages=a_stages,defender_stages=d_stages,attacker_burned=burned,roll=r) for r in range(85,101)]

def _accuracy(move):
    return 0.30 if is_ohko_move(move) else ((move.accuracy or 100)/100)

def _threat(mon: dict, opponent: dict, params: PolicyParams) -> float:
    species=opponent.get("species",""); moves=opponent.get("known_moves",[])
    if not moves:
        # Static public learnset prior, sorted by base power; never inspect hidden team state.
        moves=sorted((x for x in DATA.learnsets.get(species,set()) if x in DATA.moves and DATA.moves[x].learnable_in_gen4 and is_move_supported(DATA.moves[x]) and DATA.moves[x].power),
                     key=lambda x:(DATA.moves[x].power or 0)*(DATA.moves[x].accuracy or 100),reverse=True)[:8]
    hp=max(1,int(mon.get("current_hp",round(mon.get("max_hp",1)*mon.get("hp_percent",100)/100))))
    scores=[]
    for mid in moves:
        m=DATA.moves.get(mid); ds=_damages(species,mid,mon["species"],opponent.get("stat_stages"),mon.get("stat_stages"),opponent.get("status")=="burn")
        if not m or not any(ds): continue
        exp=min(hp,sum(ds)/len(ds)*_accuracy(m))
        ko=sum(d>=hp for d in ds)/len(ds)*_accuracy(m)
        scores.append(exp/hp + params.ko_bonus*ko)
    return max(scores,default=0.0)

def _offense(mon: dict, opponent: dict, params: PolicyParams) -> tuple[float, list[tuple[float,dict]]]:
    species=mon.get("species",""); target=opponent.get("species","")
    target_max=calc_stats(DATA.pokemon[target])["hp"] if target in DATA.pokemon else 1
    target_hp=max(1,int(target_max*opponent.get("hp_percent",100)/100))
    moves=mon.get("moves",[]); scored=[]
    for i,mv in enumerate(moves):
        mid=mv.get("identifier",""); m=DATA.moves.get(mid)
        if not m: continue
        if int(mv.get("pp",1) or 0) <= 0: continue
        ds=_damages(species,mid,target,mon.get("stat_stages"),opponent.get("stat_stages"),mon.get("status")=="burn")
        if not any(ds): continue
        acc=_accuracy(m); exp=sum(ds)/len(ds)*acc
        ko=sum(d>=target_hp for d in ds)/len(ds)*acc
        priority=m.priority or 0
        # Priority only matters as an advantage when slower; capped to avoid overpowering damage.
        target_data=DATA.pokemon.get(target)
        target_speed=calc_stats(target_data)["spe"] if target_data else 0
        faster=mon.get("stats",{}).get("spe",0) >= target_speed
        pr=params.priority*max(0,priority)*(0.4 if faster else 1.0)
        score=params.damage*exp/max(1,target_max) + params.ko_bonus*ko + params.accuracy*(acc-1)
        score+=pr
        if m.drain>0: score+=params.drain*min(1,(exp*m.drain/100)/max(1,mon.get("max_hp",1)))
        if m.drain<0: score-=params.recoil*exp*abs(m.drain)/100/max(1,mon.get("max_hp",1))
        # Existing PP is observable and the policy avoids exhausting the only viable move.
        score+=0.015 if mv.get("pp",1)>1 else -0.035
        scored.append((score,{"action":"move","index":i}))
    return max((s for s,_ in scored),default=0.0),scored

def _choose(obs: dict, params: PolicyParams, allow_switch=True):
    actions=obs.get("legal_actions",[]); moves=[a for a in actions if a.get("action") in ("move","struggle")]; switches=[a for a in actions if a.get("action")=="switch"]
    own=obs.get("active_pokemon",{}); opp=obs.get("opponent_active",{}); bench=obs.get("bench",[])
    if not moves:
        if not switches:return {"action":"struggle"}
        return max(switches,key=lambda a:(_replacement_score(next((p for p in bench if p.get("index")==a["index"]),{}),opp,params),-a["index"]))
    if any(a.get("action")=="struggle" for a in moves) and not any(a.get("action")=="move" for a in moves): return {"action":"struggle"}
    _, scores=_offense(own,opp,params)
    best=max(scores,key=lambda p:(p[0],-p[1]["index"]))[1] if scores else moves[0]
    if allow_switch and switches:
        current_threat=_threat(own,opp,params)
        current_hp=max(1,own.get("current_hp",1))
        move_s=max((s for s,_ in scores),default=0)
        own_cost=DATA.costs.get(own.get("species",""),0)
        # A cheap, nearly spent lead can absorb a predicted knockout while the team takes its best attack.
        if own_cost<=3 and current_hp/max(1,own.get("max_hp",1)) < current_threat:
            move_s += params.sacrifice_penalty
        candidates=[]
        for act in switches:
            mon=next((p for p in bench if p.get("index")==act.get("index") and not p.get("fainted")),None)
            if mon is None:continue
            cand=_replacement_score(mon,opp,params)
            # Voluntary switches must have material strategic advantage after paying a turn.
            if cand > move_s + params.switch_cost and current_threat*current_hp > 0.10:
                candidates.append((cand,act))
        if candidates:
            val,act=max(candidates,key=lambda x:(x[0],-x[1]["index"]))
            if val > move_s + params.switch_gain*current_threat:
                return act
    return best if best in actions else moves[0]

def _replacement_score(mon: dict, opp: dict, params: PolicyParams):
    if not mon or not mon.get("species"):return -1
    offense,_=_offense(mon,opp,params)
    incoming=_threat(mon,opp,params)
    hp=max(0,mon.get("current_hp",0))/max(1,mon.get("max_hp",1))
    cost=DATA.costs.get(mon.get("species",""),0)
    return offense - params.switch_risk*incoming + params.survival*hp - params.preserve_counter*cost/14

def choose_v1(observation: dict, params: PolicyParams | None=None):
    """Greedy damage aware, no voluntary switching."""
    return _choose(observation,params or PolicyParams(),False)

def choose_v2(observation: dict, params: PolicyParams | None=None):
    """Tactical selection and observation-only switching / replacement."""
    return _choose(observation,params or PolicyParams(),True)

def choose_v3(observation: dict, params: PolicyParams | None=None):
    """Bounded-policy placeholder: V2 fallback; no unbenchmarked expectimax."""
    return choose_v2(observation,params)

POLICIES={"V0":v0,"V1":choose_v1,"V2":choose_v2,"V3":choose_v3}
