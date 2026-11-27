"""Deterministic local-only synthetic opponents from the confirmed nine-species pool."""
from __future__ import annotations
import itertools,json,random,sys,time
from pathlib import Path
from typing import Any
from src.phase4_common import DATA,CANONICAL,PHASE4,ENGINE_HASH,digest,json_atomic
from engine.cynthia import CynthiaBot
from engine.battle import Battle
from engine.validator import validate_team
from engine.runner import run_battle
from engine.baseline_policy import choose_move
from engine.stats import calc_stats
from engine.damage import calculate_damage

PUBLIC_TEAM=CynthiaBot("public").team
FAMILIES=("uniform","strength","optimized","coverage","high_accuracy","aggressive")
BEHAVIORS=("public","aggressive","accuracy","ko","conservative_switch","mixed","aggressive_switch")
ORDERS=("seeded_random","strongest_first","speed_lead","bulky_lead","coverage_lead","public")

def enumerate_rosters():return list(itertools.combinations(CANONICAL,6))

def legal_moves(species):
    return sorted(m for m in DATA.learnsets.get(species,set()) if m in DATA.moves and DATA.moves[m].learnable_in_gen4 and __import__('engine.data',fromlist=['is_move_supported']).is_move_supported(DATA.moves[m]))

def _score(species,mid):
    m=DATA.moves[mid]; p=DATA.pokemon[species]
    return (m.power or 0)*(m.accuracy or 100)/100*(1.5 if m.type in p.types else 1)*(1+0.3*(m.priority or 0))+max(0,m.drain)*0.15

def choose_moves(species,family,rng, intelligence=None):
    legal=legal_moves(species)
    if family=="uniform":return rng.sample(legal,4)
    if family=="strength":
        pool=sorted(legal,key=lambda m:_score(species,m),reverse=True)[:max(8,min(18,len(legal)))];out=[]
        while len(out)<4 and pool:
            m=rng.choices(pool,weights=[max(.01,_score(species,x)) for x in pool],k=1)[0];pool.remove(m);out.append(m)
        return out
    if family=="high_accuracy":
        pool=sorted(legal,key=lambda m:(_score(species,m),(DATA.moves[m].accuracy or 100)),reverse=True)[:max(8,min(18,len(legal)))];out=[]
        while len(out)<4 and pool:
            m=rng.choices(pool,weights=[max(.01,_score(species,x)) for x in pool],k=1)[0];pool.remove(m);out.append(m)
        return out
    if family=="aggressive":
        pool=sorted(legal,key=lambda m:((DATA.moves[m].power or 0),_score(species,m)),reverse=True)[:max(8,min(18,len(legal)))];return rng.sample(pool,4)
    if family in ("optimized","coverage") and intelligence:
        fs=intelligence["species"][species]["families"]
        options=[x for x in (("coverage","mixed","reliable") if family=="coverage" else ("mixed","physical","special","reliable","high_power")) if x in fs]
        key=rng.choice(options) if options else ("coverage" if family=="coverage" else "mixed")
        if key in fs:return list(fs[key])
    # Independent generated coverage-biased legal set.
    ranked=sorted(legal,key=lambda m:_score(species,m),reverse=True); result=[]; types=set()
    while ranked and len(result)<4:
        m=max(ranked,key=lambda x:_score(species,x)+(8 if DATA.moves[x].type not in types else 0))
        ranked.remove(m);result.append(m);types.add(DATA.moves[m].type)
    return result

def order_team(team, order, rng):
    if order=="seeded_random": rng.shuffle(team)
    elif order=="strongest_first": team.sort(key=lambda x:sum(_score(x["species"],m) for m in x["moves"]),reverse=True)
    elif order=="speed_lead": team.sort(key=lambda x:calc_stats(DATA.pokemon[x["species"]])["spe"],reverse=True)
    elif order=="bulky_lead": team.sort(key=lambda x:calc_stats(DATA.pokemon[x["species"]])["hp"]+calc_stats(DATA.pokemon[x["species"]])["def"]+calc_stats(DATA.pokemon[x["species"]])["spd"],reverse=True)
    elif order=="coverage_lead": team.sort(key=lambda x:sum(_score(x["species"],m) for m in x["moves"]),reverse=True)
    elif order=="public":
        rank={x["species"]:i for i,x in enumerate(PUBLIC_TEAM)};team.sort(key=lambda x:rank.get(x["species"],99))
    return team

def generate_config(roster, config_id, seed, intelligence=None):
    rng=random.Random(f"canonical-v1|{seed}|{config_id}|{'/'.join(roster)}")
    family=FAMILIES[config_id%len(FAMILIES)];behavior=BEHAVIORS[config_id%len(BEHAVIORS)];order=ORDERS[(config_id+seed)%len(ORDERS)]
    if set(roster)=={x["species"] for x in PUBLIC_TEAM} and config_id==0:
        team=[dict(p) for p in PUBLIC_TEAM];family="public";order="public";behavior="public"
    else:
        team=[{"species":s,"moves":choose_moves(s,family,rng,intelligence)} for s in roster]
        team=order_team(team,order,rng)
    behavior_params={"accuracy_weight":round(rng.uniform(.65,1.55),4),"ko_bonus":round(rng.uniform(35,110),3),"switch_interval":rng.randint(3,7),"mixed_accuracy_weight":round(rng.uniform(.5,1.2),4)}
    unique=digest({"team":team,"family":family,"behavior":behavior,"order":order,"params":behavior_params,"seed":seed})[:10]
    return {"config_id":f"r{CANONICAL.index(roster[0]):02d}-c{config_id:03d}-{unique}","roster":list(roster),"team":team,"moveset_family":family,"behavior":behavior,"behavior_params":behavior_params,"order_family":order,"generator_seed":seed,"synthetic":family!="public","engine_hash":ENGINE_HASH}

def generate_bank(name,gen_seed,configs_per_roster=1,intelligence=None):
    rows=[]
    for ri,r in enumerate(enumerate_rosters()):
        for ci in range(configs_per_roster): rows.append(generate_config(r,ci,gen_seed+ri*1009+ci,intelligence))
    manifest={"bank":name,"generator_seed":gen_seed,"configurations":rows,"engine_hash":ENGINE_HASH,"roster_count":84,"balanced":True,"immutable":True,"hash":digest(rows)}
    json_atomic(PHASE4/"canonical_opponents"/f"{name}_manifest.json",manifest)
    return manifest


def _axis_rng(seed, roster, axis):
    """Independent deterministic RNG stream for one design factor."""
    return random.Random(f"canonical-design-v2|{seed}|{axis}|{'/'.join(roster)}")


def generate_design_bank(name, gen_seed, configs_per_roster=7, *,
                         design="balanced", families=None, behaviors=None, orders=None,
                         intelligence=None, output_path=None, max_factorial_configs=10000):
    """Generate an *opt-in* independent-factor opponent bank; never overwrites old banks.

    Balanced sampling independently shuffles each factor within each roster before
    pairing rows, avoiding the v1 fixed index pairing of move family and behavior.
    ``factorial`` enumerates every family x behavior x order cell and is opt-in only.
    Calling this function does not persist files unless ``output_path`` is supplied.
    """
    families=tuple(families or FAMILIES)
    behaviors=tuple(behaviors or BEHAVIORS)
    orders=tuple(orders or ORDERS)
    if not families or not behaviors or not orders:
        raise ValueError("Each design factor must contain at least one value")
    if design not in {"balanced", "factorial"}:
        raise ValueError("design must be 'balanced' or 'factorial'")
    cells=list(itertools.product(families,behaviors,orders)) if design=="factorial" else None
    per_roster=len(cells) if cells is not None else int(configs_per_roster)
    total=84*per_roster
    if per_roster < 1: raise ValueError("configs_per_roster must be positive")
    if design=="factorial" and total>max_factorial_configs:
        raise ValueError(f"Factorial design would create {total} configs (limit {max_factorial_configs}); narrow the factors or explicitly raise the limit")
    configs=[]
    for ri, roster in enumerate(enumerate_rosters()):
        if cells is not None:
            assignments=cells
        else:
            # Independent, deterministic random permutations make factor pairings
            # vary by roster while retaining marginal coverage for each axis.
            picks=[]
            for axis, values in (("moveset_family",families),("behavior",behaviors),("team_order",orders)):
                vals=list(values); rng=_axis_rng(gen_seed+ri*1009,roster,axis); rng.shuffle(vals)
                picks.append([vals[i % len(vals)] for i in range(per_roster)])
            assignments=list(zip(*picks))
        for ci, (family, behavior, order) in enumerate(assignments):
            move_rng=_axis_rng(gen_seed+ri*1009+ci,roster,"moveset_values")
            team=[{"species":s,"moves":choose_moves(s,family,move_rng,intelligence)} for s in roster]
            order_rng=_axis_rng(gen_seed+ri*1009+ci,roster,"team_permutation")
            team=order_team(team,order,order_rng)
            param_rng=_axis_rng(gen_seed+ri*1009+ci,roster,"behavior_params")
            params={"accuracy_weight":round(param_rng.uniform(.65,1.55),4),
                    "ko_bonus":round(param_rng.uniform(35,110),3),
                    "switch_interval":param_rng.randint(3,7),
                    "mixed_accuracy_weight":round(param_rng.uniform(.5,1.2),4)}
            cid=digest({"seed":gen_seed,"roster":roster,"cell":(family,behavior,order),"index":ci})[:10]
            configs.append({"config_id":f"v2-r{ri:02d}-c{ci:04d}-{cid}","roster":list(roster),"team":team,
                            "moveset_family":family,"behavior":behavior,"behavior_params":params,
                            "order_family":order,"generator_seed":gen_seed,"synthetic":True,
                            "design_version":"independent-factors-v2","engine_hash":ENGINE_HASH})
    assignments_hash=digest([{k:c[k] for k in ("roster","moveset_family","behavior","order_family")} for c in configs])
    manifest={"bank":name,"generator_seed":gen_seed,"design_version":"independent-factors-v2",
              "design":design,"factor_levels":{"moveset_family":list(families),"behavior":list(behaviors),"order_family":list(orders)},
              "roster_count":84,"configurations_per_roster":per_roster,"configuration_count":len(configs),
              "balanced_rosters":True,"factor_assignment_sha256":assignments_hash,"configurations":configs,
              "engine_hash":ENGINE_HASH,"immutable":True}
    manifest["hash"]=digest({k:v for k,v in manifest.items() if k!="hash"})
    if output_path is not None:
        path=Path(output_path)
        if path.exists(): raise FileExistsError(f"Refusing to overwrite existing opponent bank: {path}")
        path.parent.mkdir(parents=True,exist_ok=True);json_atomic(path,manifest)
    return manifest

def _behavior_action(obs,opponent_config,previous=None):
    behavior=opponent_config["behavior"];params=opponent_config.get("behavior_params",{})
    if behavior=="public": return previous.choose_move(obs)
    actions=obs.get("legal_actions",[]); ms=[a for a in actions if a.get("action")=="move"]
    ss=[a for a in actions if a.get("action")=="switch"]
    if not ms:return max(ss,key=lambda a:-a.get("index",0)) if ss else {"action":"struggle"}
    own=obs["active_pokemon"]; opp=obs["opponent_active"]
    scores=[]
    for act in ms:
        mv=own["moves"][act["index"]];m=DATA.moves[mv["identifier"]];d=DATA.pokemon[own["species"]];t=DATA.pokemon[opp["species"]]
        damage=sum(calculate_damage(d,t,m,DATA.type_chart,roll=x) for x in range(85,101))/16
        acc=(m.accuracy or 100)/100
        score=damage*(acc**params.get("accuracy_weight",1) if behavior=="accuracy" else (acc**params.get("mixed_accuracy_weight",.75) if behavior=="mixed" else 1))
        hp=calc_stats(t)["hp"]*opp.get("hp_percent",100)/100
        if behavior in ("ko","mixed"):score+=params.get("ko_bonus",70) if damage>=hp else 0
        scores.append((score,-act["index"],act))
    best=max(scores)[2]
    if ss and behavior in ("aggressive_switch","conservative_switch"):
        rngscore=obs["turn"]
        interval=max(2,int(params.get("switch_interval",4)))
        if behavior=="aggressive_switch" and rngscore%interval==0:return ss[0]
        if behavior=="conservative_switch" and rngscore%(interval+2)==0:return ss[0]
    return best

def run_custom_battle(player_team, opponent_config, seed, policy, budget=None):
    """Battle-loop adapter using official Battle semantics and legal observations."""
    cynthia=CynthiaBot("public") if opponent_config["behavior"]=="public" else None
    if cynthia is not None:
        # Reuse the published policy implementation with this locally generated legal roster.
        cynthia.team=[dict(p) for p in opponent_config["team"]]
    if budget:budget.reserve()
    opp_team=cynthia.team_for_seed(seed) if cynthia is not None and opponent_config.get("public_shuffle",True) else opponent_config["team"]
    battle=Battle(team_a=player_team,team_b=opp_team,seed=seed,data=DATA,debug=False,variant="public" if cynthia else "phase4_synthetic")
    while not battle.is_over:
        if battle.needs_replacement("a"):
            obs=battle.observation("a");a=policy(obs);valid=[x["index"] for x in obs["legal_actions"] if x["action"]=="switch"]
            i=a.get("index") if a.get("action")=="switch" else None
            battle.replace("a",i if i in valid else valid[0])
        if battle.needs_replacement("b"):
            obs=battle.observation("b");a=_behavior_action(obs,opponent_config,cynthia);valid=[x["index"] for x in obs["legal_actions"] if x["action"]=="switch"]
            i=a.get("index") if a.get("action")=="switch" else None
            battle.replace("b",i if i in valid else valid[0])
        if battle.is_over:break
        if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
            battle.step(policy(battle.observation("a")),_behavior_action(battle.observation("b"),opponent_config,cynthia))
    return {"result":"win" if battle.winner=="a" else "loss","winner":battle.winner,"turns":battle.turn,"end_reason":battle.end_reason,"first_faint_a":battle.first_faint.get("a"),"first_faint_b":battle.first_faint.get("b")}

def public_equivalence(team,seeds=(3,17,286346),budget=None):
    from engine.baseline_policy import choose_move
    public_config={"team":PUBLIC_TEAM,"behavior":"public"}
    rows=[]
    for seed in seeds:
        if budget:budget.reserve()
        official=run_battle(team,seed=seed,variant="public",policy=None,debug=False)
        local=run_custom_battle(team,public_config,seed,choose_move,budget)
        rows.append({"seed":seed,"official":{k:official[k] for k in ("result","winner","turns","end_reason","first_faint_a","first_faint_b")},"harness":local,"equal":all(official[k]==local[k] for k in ("result","winner","turns","end_reason","first_faint_a","first_faint_b"))})
    return rows

def validate_configs(manifest):
    for c in manifest["configurations"]:
        if len(c["team"])!=6 or len(set(x["species"] for x in c["team"]))!=6 or not set(c["roster"])<=set(CANONICAL):raise ValueError(c["config_id"])
        for mon in c["team"]:
            if len(mon["moves"])!=4:raise ValueError(f"Wrong move count: {mon}")
            if c["synthetic"] and any(m not in legal_moves(mon["species"]) for m in mon["moves"]):raise ValueError(f"Illegal synthetic move: {mon}")
            if any(m not in DATA.moves for m in mon["moves"]):raise ValueError(f"Unknown public engine move: {mon}")
    return True

if __name__=="__main__":
    intelligence=json.loads((PHASE4/"canonical_movesets.json").read_text())
    for name,seed in (("training",410001),("validation",520003),("holdout",630007)):
        validate_configs(generate_bank(name,seed,7,intelligence))
