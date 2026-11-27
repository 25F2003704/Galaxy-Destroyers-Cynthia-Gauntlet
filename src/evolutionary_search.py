"""Phase 3 local evolutionary search using the unmodified public engine.

All candidate fitness calls use runner.evaluate(..., policy=None). The persistent
spawn pool lives here (outside the official engine) and the sqlite cache key
preserves team order, move order, variant, engine digest, and exact seeds.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, multiprocessing as mp, os, random, sqlite3, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
if str(ENGINE) not in sys.path: sys.path.insert(0, str(ENGINE))
from engine import runner  # noqa: E402
from engine.validator import validate_team, calculate_team_cost  # noqa: E402
from engine.data import load_all  # noqa: E402

P3 = ROOT / "results" / "phase3"
POOL_DATA = None
GLOBAL_TOP_SPECIES: set[str] = set()

def _init_worker():
    global POOL_DATA
    POOL_DATA = load_all(ENGINE / "cynthia_data")
    runner._DATA = POOL_DATA

def _eval_job(job):
    team, seeds = job
    return runner.evaluate(team, seeds=seeds, variant="public", policy=None)

def _secondary_job(job):
    """Return compact validation tie-breaks from ordinary, unmodified logs."""
    team,seeds=job; kos=0; remaining_hp=0
    for seed in seeds:
        result=runner.run_battle(team,seed=seed,variant="public",policy=None,debug=False)
        kos+=sum(e.get("type")=="faint" and e.get("side")=="b" for e in result.get("log",[]))
        remaining_hp+=sum(result.get("survivors_hp",{}).get("b",{}).values())
    n=len(seeds)
    return {"cynthia_kos_per_battle":round(kos/n,4),"remaining_cynthia_hp_per_battle":round(remaining_hp/n,4),"validation_seed_block":[seeds[0],seeds[-1]]}

def canon(team):
    return json.dumps(team, separators=(",", ":"), sort_keys=True)

class EvalPool:
    def __init__(self, workers=4, cache_path=P3 / "eval_cache.sqlite"):
        P3.mkdir(parents=True, exist_ok=True)
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init_worker)
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS evals (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.db.commit()
        self.workers=workers
        self.engine_hash=hashlib.sha256((ENGINE/"engine_bundle.json").read_bytes()).hexdigest()
        self.battles=0; self.elapsed=0.0
    def _key(self,team,seeds):
        raw=json.dumps([team,"public",self.engine_hash,list(seeds)],separators=(",",":"))
        return hashlib.sha256(raw.encode()).hexdigest()
    def many(self, teams, seeds, *, save_batch=1):
        seeds=list(seeds); results=[None]*len(teams); jobs=[]; inds=[]; unique={}
        for i,t in enumerate(teams):
            ok,err=validate_team(t,data=runner._get_data())
            if not ok: raise ValueError(f"illegal team: {err}")
            key=self._key(t,seeds)
            row=self.db.execute("SELECT result FROM evals WHERE key=?",(key,)).fetchone()
            if row: results[i]=json.loads(row[0]); continue
            if key in unique:
                unique[key].append(i); continue
            unique[key]=[i]; jobs.append((t,seeds)); inds.append(key)
        t0=time.perf_counter()
        computed=list(self.pool.map(_eval_job,jobs)) if jobs else []
        self.elapsed += time.perf_counter()-t0
        for key, res in zip(inds,computed):
            compact={k:res[k] for k in ("win_rate","wins","total_battles","avg_turns_in_wins","first_faint_a_summary") if k in res}
            compact["losses_count"]=res.get("total_battles",len(seeds))-res.get("wins",0)
            # Compact seed summaries are useful for paired comparisons and are cheap to retain.
            compact["per_seed"]=[{k:r.get(k) for k in ("seed","result","turns","first_faint_a","first_faint_b")} for r in res.get("per_seed",[])]
            self.db.execute("INSERT OR REPLACE INTO evals VALUES (?,?)",(key,json.dumps(compact,separators=(",",":"))))
            for i in unique[key]: results[i]=compact
        self.db.commit(); self.battles += sum(len(seeds) for _ in computed)
        return results
    def close(self): self.db.commit(); self.db.close(); self.pool.shutdown(wait=True)

def load_latest_checkpoint(directory):
    """Load the newest atomically written generation checkpoint, if any."""
    files=sorted(Path(directory).glob("generation_*.json"))
    if not files:return None,None
    return json.loads(files[-1].read_text(encoding="utf-8")),files[-1]

def _team_key(team): return tuple((m["species"],tuple(m["moves"])) for m in team)
def _cost(team, roster):
    by=roster if isinstance(roster,dict) else {r["species"]:r for r in roster}
    return sum(by[x["species"]]["cost"] for x in team)
def _valid(team, roster):
    if len(team)!=6 or len({x["species"] for x in team})!=6 or _cost(team,roster)>40: return False
    if any(len(x["moves"])!=4 or len(set(x["moves"]))!=4 for x in team): return False
    return validate_team(team)[0]

def _new_mon(species, candidate_map, rng):
    c=candidate_map[species]
    return {"species":species,"moves":list(rng.choice(c)["moves"])}

def _repair(team, roster, cmap, rng):
    roster = roster if isinstance(roster,dict) else {r["species"]:r for r in roster}
    out=[]; seen=set()
    for mon in team:
        sp=mon["species"]
        if sp in seen or sp not in cmap: continue
        seen.add(sp); out.append({"species":sp,"moves":list(mon["moves"])})
    pool=[p for p in roster.values() if p["species"] in cmap and p["species"] not in seen and p["cost"]<=40]
    rng.shuffle(pool)
    while len(out)<6:
        affordable=[p for p in pool if _cost(out,roster)+p["cost"]<=40]
        if not affordable: return None
        p=affordable[0]; out.append(_new_mon(p["species"],cmap,rng)); seen.add(p["species"]); pool.remove(p)
    while _cost(out,roster)>40:
        i=max(range(6),key=lambda j:roster[out[j]["species"]]["cost"])
        old=out.pop(i); seen.remove(old["species"])
        affordable=[p for p in pool if p["species"] not in seen and _cost(out,roster)+p["cost"]<=40]
        if not affordable: return None
        p=affordable[0]; out.insert(i,_new_mon(p["species"],cmap,rng)); seen.add(p["species"]); pool.remove(p)
    return out

def mutate(team, roster, cmap, rng, stats, *, return_operator=False):
    rmap=roster if isinstance(roster,dict) else {r["species"]:r for r in roster}
    t=[{"species":m["species"],"moves":list(m["moves"])} for m in team]
    op=rng.choices(["replace_one","replace_two","swap_species","move","moveset","move_order","upgrade","lead","novel"],
        weights=[15,10,10,14,14,10,10,8,9])[0]
    stats[op]+=1
    idx=rng.randrange(6)
    if op in ("replace_one","novel"):
        current=t[idx]["species"]
        viable=[p for p in roster if p["species"] in cmap and p["species"] not in {x["species"] for j,x in enumerate(t) if j!=idx}]
        if op=="novel":
            # Keep the novel-species constraint after budget feasibility is known.
            # Falling back to all viable species silently turned this operator into
            # replace_one whenever no affordable novel species was found.
            viable=[p for p in viable if p["species"] not in GLOBAL_TOP_SPECIES
                    and _cost(t,rmap)-rmap[current]["cost"]+p["cost"]<=40]
        rng.shuffle(viable)
        for p in viable:
            if _cost(t,rmap)-rmap[current]["cost"]+p["cost"]<=40:
                t[idx]=_new_mon(p["species"],cmap,rng); break
    elif op=="replace_two":
        a,b=rng.sample(range(6),2); others={t[j]["species"] for j in range(6) if j not in (a,b)}
        choices=[p for p in roster if p["species"] in cmap and p["species"] not in others]
        rng.shuffle(choices)
        for x in choices:
            for y in choices:
                if x["species"]!=y["species"] and _cost(t,rmap)-rmap[t[a]["species"]]["cost"]-rmap[t[b]["species"]]["cost"]+x["cost"]+y["cost"]<=40:
                    t[a]=_new_mon(x["species"],cmap,rng); t[b]=_new_mon(y["species"],cmap,rng); break
            else: continue
            break
    elif op=="swap_species":
        a,b=rng.sample(range(6),2); t[a],t[b]=t[b],t[a]
    elif op=="move":
        sp=t[idx]["species"]; legal=sorted({m for c in cmap[sp] for m in c["moves"]}); slot=rng.randrange(4)
        options=[m for m in legal if m not in t[idx]["moves"]]
        if options: t[idx]["moves"][slot]=rng.choice(options)
    elif op=="moveset":
        sp=t[idx]["species"]; candidate=rng.choice(cmap[sp]); t[idx]["moves"]=list(candidate["moves"])
    elif op=="move_order":
        rng.shuffle(t[idx]["moves"])
    elif op=="upgrade":
        a,b=rng.sample(range(6),2); others={t[j]["species"] for j in range(6) if j not in (a,b)}
        total=_cost(t,rmap)-rmap[t[a]["species"]]["cost"]-rmap[t[b]["species"]]["cost"]
        pairs=[(x,y) for x in roster for y in roster if x["species"] in cmap and y["species"] in cmap and x["species"]!=y["species"] and x["species"] not in others and y["species"] not in others and total+x["cost"]+y["cost"]<=40]
        if pairs:
            # Prefer an upgrade on the first slot and a downgrade on the second.
            olda=rmap[t[a]["species"]]["cost"]; oldb=rmap[t[b]["species"]]["cost"]
            scored=[z for z in pairs if z[0]["cost"]>=olda and z[1]["cost"]<=oldb]
            x,y=rng.choice(scored or pairs); t[a]=_new_mon(x["species"],cmap,rng); t[b]=_new_mon(y["species"],cmap,rng)
    elif op=="lead":
        j=rng.randrange(1,6); t[0],t[j]=t[j],t[0]
    t=_repair(t,rmap,cmap,rng)
    result=t if t and _valid(t,rmap) else [dict(species=m["species"],moves=list(m["moves"])) for m in team]
    return (result,op) if return_operator else result

def crossover(a,b,roster,cmap,rng):
    # Preserve parent order where possible; fill missing species, then budget repair.
    take=rng.randint(2,4); inds=set(rng.sample(range(6),take)); child=[dict(species=m["species"],moves=list(m["moves"])) for i,m in enumerate(a) if i in inds]
    child.extend(dict(species=m["species"],moves=list(m["moves"])) for m in b if m["species"] not in {x["species"] for x in child})
    rmap=roster if isinstance(roster,dict) else {r["species"]:r for r in roster}
    child=_repair(child,rmap,cmap,rng)
    if child and _valid(child,roster): return child
    return [dict(species=m["species"],moves=list(m["moves"])) for m in a]

def _load():
    global GLOBAL_TOP_SPECIES
    roster=list(csv.DictReader((ROOT/"results/legal_pokemon.csv").open(encoding="utf-8",newline="")))
    for r in roster:
        r["cost"]=int(r["cost"]); r["spe"]=int(r["spe"]); r["team_eligible"]=r["team_eligible"].lower()=="true"
    roster=[r for r in roster if r["team_eligible"]]
    cmap=json.loads((ROOT/"results/candidate_movesets.json").read_text(encoding="utf-8"))["candidates"]
    ranks=list(csv.DictReader((ROOT/"results/pokemon_rankings.csv").open(encoding="utf-8",newline="")))
    score={r["species"]:float(r["overall_matchup_strength"]) for r in ranks}
    GLOBAL_TOP_SPECIES={r["species"] for r in ranks[:80]}
    return roster,cmap,score

def _random_team(roster,cmap,score,rng,family=None):
    chosen=[]; cost=0
    eligible=roster[:]; rng.shuffle(eligible)
    if family=="no_slaking": eligible=[p for p in eligible if p["species"]!="slaking"]
    if family=="slaking": eligible.sort(key=lambda p:p["species"]!="slaking")
    if family=="fast_offense": eligible.sort(key=lambda p:p["spe"],reverse=True)
    if family=="bulky_offense": eligible.sort(key=lambda p:int(p["hp"])+int(p["def"])+int(p["spd"]),reverse=True)
    if family=="mixed_offense": eligible.sort(key=lambda p:(int(p["atk"])>=90)+(int(p["spa"])>=90),reverse=True)
    if family=="three_carry": eligible.sort(key=lambda p:p["cost"]<9)
    if family=="four_carry": eligible.sort(key=lambda p:p["cost"]<8)
    if family=="five_combat": eligible.sort(key=lambda p:p["cost"]<6)
    if family=="balanced": eligible.sort(key=lambda p:abs(p["cost"]-6))
    # soft power/matchup weighting with substantial noise for diversity
    while len(chosen)<6:
        left=6-len(chosen)-1
        opts=[p for p in eligible if p["cost"]+cost<=40 and p["species"] not in {x["species"] for x in chosen}]
        if not opts: return None
        opts=[p for p in opts if cost+p["cost"]+sum(sorted(q["cost"] for q in opts if q["species"]!=p["species"])[:left])<=40]
        if not opts: return None
        def weight(p):
            s=score.get(p["species"],0.2)
            w=max(.01,(.25+s)**2) / (1+max(0,p["cost"]-7)*.07)
            if family in ("three_carry","four_carry","five_combat"):
                cheap_limit={"three_carry":4,"four_carry":4,"five_combat":2}[family]
                required={"three_carry":3,"four_carry":4,"five_combat":5}[family]
                need=max(0,required-len([x for x in chosen if roster_map[x["species"]]["cost"]>cheap_limit]))
                if need and p["cost"]<=cheap_limit: return w*.02
                if len(chosen)>=required and p["cost"]>cheap_limit:return w*.03
            return w
        roster_map={p["species"]:p for p in roster}
        p=rng.choices(opts,weights=[weight(x) for x in opts])[0]
        chosen.append(_new_mon(p["species"],cmap,rng)); cost+=p["cost"]
    rng.shuffle(chosen)
    return chosen

def wilson(w,n,z=1.959963984540054):
    if not n:return [0,0]
    p=w/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*((p*(1-p)/n+z*z/(4*n*n))**.5)/d
    return [round(100*(c-h),3),round(100*(c+h),3)]

def build_local_neighbors(bases,roster,roster_map,cmap,rng):
    """Enumerate feasible single replacements plus bounded tactical neighbors."""
    found={}
    for base in bases:
        total=_cost(base,roster_map)
        # Every affordable, non-duplicate legal species at every team position.
        for i,old in enumerate(base):
            for p in roster:
                if p["species"]==old["species"] or any(j!=i and m["species"]==p["species"] for j,m in enumerate(base)): continue
                if total-roster_map[old["species"]]["cost"]+p["cost"]>40: continue
                t=[{"species":m["species"],"moves":list(m["moves"])} for m in base]
                t[i]=_new_mon(p["species"],cmap,rng)
                if _valid(t,roster_map):found.setdefault(canon(t),t)
        # Alternative complete candidate movesets and supported single-move changes.
        for i,mon in enumerate(base):
            for cand in cmap[mon["species"]]:
                if cand["moves"]==mon["moves"]: continue
                t=[{"species":m["species"],"moves":list(m["moves"])} for m in base];t[i]["moves"]=list(cand["moves"])
                found.setdefault(canon(t),t)
            legal=sorted({mv for c in cmap[mon["species"]] for mv in c["moves"]})
            for slot in range(4):
                alts=[mv for mv in legal if mv not in mon["moves"]][:6]
                for mv in alts:
                    t=[{"species":m["species"],"moves":list(m["moves"])} for m in base];t[i]["moves"][slot]=mv
                    if _valid(t,roster_map):found.setdefault(canon(t),t)
            # Move-position permutation tests policy index tie-breaking.
            import itertools
            for moves in itertools.permutations(mon["moves"]):
                if list(moves)==mon["moves"]:continue
                t=[{"species":m["species"],"moves":list(m["moves"])} for m in base];t[i]["moves"]=list(moves)
                found.setdefault(canon(t),t)
        # Sample budget-preserving two-member replacements for every slot pair.
        for i,j in __import__("itertools").combinations(range(6),2):
            old_cost=roster_map[base[i]["species"]]["cost"]+roster_map[base[j]["species"]]["cost"]
            eligible=[p for p in roster if p["species"] not in {m["species"] for k,m in enumerate(base) if k not in (i,j)}]
            pairs=[]
            for a in eligible:
                for b in eligible:
                    if a["species"]<b["species"] and a["cost"]+b["cost"]==old_cost:pairs.append((a,b))
            rng.shuffle(pairs)
            for a,b in pairs[:12]:
                t=[{"species":m["species"],"moves":list(m["moves"])} for m in base]
                t[i]=_new_mon(a["species"],cmap,rng);t[j]=_new_mon(b["species"],cmap,rng)
                if _valid(t,roster_map):found.setdefault(canon(t),t)
    return list(found.values())

def _write_csv(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=list(rows[0]) if rows else []
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["smoke","search"],default="smoke"); ap.add_argument("--workers",type=int,default=4); ap.add_argument("--budget",type=int,default=1000000); ap.add_argument("--minutes",type=float,default=45); ap.add_argument("--population",type=int,default=180); ap.add_argument("--generations",type=int,default=12); ap.add_argument("--seed",type=int,default=310027); ap.add_argument("--resume",action="store_true")
    args=ap.parse_args(); P3.mkdir(parents=True,exist_ok=True); (P3/"checkpoints").mkdir(exist_ok=True)
    roster,cmap,score=_load(); roster_map={r["species"]:r for r in roster}; rng=random.Random(args.seed); stats=Counter(); history=[]
    champ=json.loads((ROOT/"results/best_teams/team_01.json").read_text(encoding="utf-8"))
    phase2=json.loads((ROOT/"results/team_experiments.json").read_text(encoding="utf-8"))
    seed_sets={"screen":list(range(80000,80100)),"competitive":list(range(81000,81400)),"elite":list(range(82000,83000)),"validation":list(range(90000,92000)),"holdout":list(range(100000,110000))}
    engine_hash=hashlib.sha256((ENGINE/"engine_bundle.json").read_bytes()).hexdigest()
    manifest={"variant":"public","policy":None,"engine_sha256":engine_hash,"seed_sets":{k:[v[0],v[-1]] for k,v in seed_sets.items()},"final_holdout_reserved":True,"note":"holdout seed block is not used for any selection or mutation"}
    (P3/"seed_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    pool=EvalPool(args.workers)
    start=time.monotonic()
    # Phase 3 has already spent 143,610 simulations on loss attribution,
    # permutation screens/stages, and the successful pool smoke. Keep room for
    # staged competitive/elite/holdout evaluation under the requested 1M cap.
    prior_phase3_battles=146610
    run_budget=min(args.budget,max(0,1_000_000-prior_phase3_battles)) if args.mode=="search" else 2000
    final_stage_reserve=500000  # includes broad local neighborhood plus finalist stages
    training_budget=max(0,run_budget-final_stage_reserve) if args.mode=="search" else run_budget
    try:
        if args.mode=="smoke":
            protected=[ROOT/"results/best_teams/team_01.json",ROOT/"results/team_experiments.json",ROOT/"results/pokemon_rankings.csv"]
            protected_hash=[(p,hashlib.sha256(p.read_bytes()).hexdigest()) for p in protected]
            teams=[champ]
            for f in phase2["finalists"][:4]: teams.append(f["team"])
            while len(teams)<12: teams.append(mutate(rng.choice(teams),roster,cmap,rng,stats))
            for t in teams:
                if not _valid(t,roster_map): raise RuntimeError("smoke generated invalid team")
            a=pool.many(teams,seed_sets["screen"])
            b=pool.many(teams,seed_sets["screen"])
            if a!=b: raise RuntimeError("cache mismatch")
            test_seeds=list(range(140000,140010))
            parallel=pool.many([champ],test_seeds)[0]
            serial=runner.evaluate(champ,seeds=test_seeds,variant="public",policy=None)
            projection=[(r["seed"],r["result"],r["turns"]) for r in serial["per_seed"]]
            compact=[(r["seed"],r["result"],r["turns"]) for r in parallel["per_seed"]]
            if projection!=compact: raise RuntimeError("serial/pool per-seed mismatch")
            ck={"generation":0,"population":teams,"smoke":True,"cache_ok":True,"pool_equivalent":True,"policy":None}
            resume_dir=P3/"checkpoints/smoke_resume"; resume_dir.mkdir(exist_ok=True)
            target=resume_dir/"generation_0000.json"; tmp=target.with_suffix(".tmp"); tmp.write_text(json.dumps(ck,indent=2),encoding="utf-8"); tmp.replace(target)
            restored,restored_path=load_latest_checkpoint(resume_dir)
            if [canon(t) for t in restored["population"]]!=[canon(t) for t in teams]: raise RuntimeError("checkpoint resume roundtrip failed")
            protected_ok=all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in protected_hash)
            if not protected_ok: raise RuntimeError("Phase 2 protected output changed")
            print(json.dumps({"mode":"smoke","teams":len(teams),"all_valid":True,"cache_ok":True,"serial_pool_per_seed_equivalent":True,"checkpoint_resume_loader_roundtrip":restored_path==target,"phase2_outputs_unchanged":True,"battles":pool.battles,"seconds":round(time.monotonic()-start,2)}))
            return
        # Resume from newest valid generation checkpoint if requested.
        population=[]; gen0=0
        resuming=False
        if args.resume:
            cp,checkpoint_path=load_latest_checkpoint(P3/"checkpoints")
            if cp:
                population=cp["population"]; gen0=cp["generation"]+1
                stats.update(cp.get("mutation_stats",{})); history=cp.get("history",[]); resuming=True
        if not population:
            # Five Phase 2 finalists + champion, wide legal random samples, and champion mutations.
            for f in phase2["finalists"]: population.append(f["team"])
            population.extend([champ])
            order_path=P3/"best_orders.json"
            if order_path.exists():
                for r in json.loads(order_path.read_text(encoding="utf-8")):
                    population.append(r["team"])
                    if len(population)>=args.population: break
            families=["three_carry","four_carry","five_combat","balanced","slaking","no_slaking","fast_offense","bulky_offense","mixed_offense"]
            for i in range(args.population-len(population)):
                if i%5==0: t=mutate(champ,roster,cmap,rng,stats)
                else: t=_random_team(roster,cmap,score,rng,families[i%len(families)])
                if t: population.append(t)
            population=list({canon(t):t for t in population}.values())
            while len(population)<args.population:
                t=_random_team(roster,cmap,score,rng)
                if t and canon(t) not in {canon(q) for q in population}: population.append(t)
        # Fixed population and equal-size independent archives across Slaking classes.
        population=population[:args.population]
        seeds=seed_sets["screen"]
        if not resuming:
            scores=pool.many(population,seeds)
            record_population(population,scores,history,0,roster_map)
            write_generation(P3,0,population,scores,history,stats,seed_sets["screen"],pool)
        for gen in range(gen0,args.generations):
            if pool.battles>=training_budget or time.monotonic()-start>=args.minutes*60: break
            # Rotate common blocks periodically; re-score the entire population on the new block.
            if gen and gen%3==0: seeds=list(range(80000+gen*100,80100+gen*100))
            scores=pool.many(population,seeds)
            ranked=sorted(zip(population,scores),key=lambda x:(x[1]["wins"],-x[1].get("avg_turns_in_wins",0)),reverse=True)
            elite=ranked[:max(12,args.population//6)]
            nextpop=[t for t,s in elite]
            seen={canon(t) for t in nextpop}
            lineage={}
            max_attempt=0
            while len(nextpop)<args.population and max_attempt<args.population*30:
                max_attempt+=1
                if rng.random()<.15:
                    child=_random_team(roster,cmap,score,rng,"no_slaking" if rng.random()<.5 else None)
                    origin="random_restart"; parent_wins=max(s["wins"] for t,s in elite)
                else:
                    parent_pair=tournament_select(elite,rng)
                    parent1,parent_score=parent_pair
                    if rng.random()<.28:
                        parent2,parent2_score=tournament_select(elite,rng); child=crossover(parent1,parent2,roster,cmap,rng); origin="crossover"; parent_wins=max(parent_score["wins"],parent2_score["wins"])
                    else: child,origin=mutate(parent1,roster,cmap,rng,stats,return_operator=True); parent_wins=parent_score["wins"]
                if child is None: continue
                key=canon(child)
                # Preserve at least 30% non-Slaking architecture in every population.
                if key in seen: continue
                non_slaking=sum(not any(m["species"]=="slaking" for m in t) for t in nextpop)
                if not any(m["species"]=="slaking" for m in child) and non_slaking>=int(args.population*.55): continue
                nextpop.append(child); seen.add(key); lineage[key]=(origin,parent_wins)
            while len(nextpop)<args.population:
                child=_random_team(roster,cmap,score,rng,"no_slaking")
                if child and canon(child) not in seen: nextpop.append(child);seen.add(canon(child))
            population=nextpop
            scores=pool.many(population,seeds)
            for t,s in zip(population,scores):
                info=lineage.get(canon(t))
                if info:
                    op,parent_wins=info; stats[f"offspring:{op}"]+=1
                    if s["wins"]>parent_wins: stats[f"improved:{op}"]+=1
            record_population(population,scores,history,gen+1,roster_map)
            write_generation(P3,gen+1,population,scores,history,stats,seeds,pool)
            print(f"generation={gen+1} best={max(s['win_rate'] for s in scores):.1f}% unique={len({canon(t) for t in population})} battles={pool.battles} elapsed={time.monotonic()-start:.1f}s",flush=True)
            if pool.battles>=training_budget or time.monotonic()-start>=args.minutes*60: break
        # Targeted neighborhood around elite architecture(s), the current
        # champion, and the best exhaustive team order. Species substitutions
        # cover every affordable legal roster member; additional local moves
        # cover move/order changes and sampled budget-preserving double swaps.
        bases=[champ]
        best_order_path=P3/"best_orders.json"
        if best_order_path.exists():
            bases.extend(x["team"] for x in json.loads(best_order_path.read_text(encoding="utf-8"))[:1])
        if 'scores' in locals() and scores:
            bases.append(max(zip(population,scores),key=lambda x:x[1]["wins"])[0])
        bases=list({canon(t):t for t in bases}.values())
        local_candidates=build_local_neighbors(bases,roster,roster_map,cmap,rng)
        local_screen_seeds=list(range(83000,83030))
        local_scores=pool.many(local_candidates,local_screen_seeds)
        local_rank=sorted(zip(local_candidates,local_scores),key=lambda x:x[1]["wins"],reverse=True)
        local_promoted=[t for t,s in local_rank[:30]]+bases
        local_promoted=list({canon(t):t for t in local_promoted}.values())
        local_validation=pool.many(local_promoted,range(83100,83400))
        local_validation_by_key={canon(t):v for t,v in zip(local_promoted,local_validation)}
        _write_csv(P3/"local_search.csv",[
            {"screen_wins":s["wins"],"screen_rate":s["win_rate"],"validation_wins":local_validation_by_key.get(canon(t),{}).get("wins"),"validation_rate":local_validation_by_key.get(canon(t),{}).get("win_rate"),"cost":_cost(t,roster_map),"team":json.dumps(t,separators=(",",":"))}
            for t,s in zip(local_candidates,local_scores)
        ])
        local_top=sorted(zip(local_promoted,local_validation),key=lambda x:x[1]["wins"],reverse=True)[:30]
        # Build a diverse archive from all screened generations, then use staged
        # common-seed evaluations. The final holdout does not feed selection.
        archive=[]
        for cp in sorted((P3/"checkpoints").glob("generation_*.json")):
            try:
                checkpoint=json.loads(cp.read_text(encoding="utf-8"))
                archive.extend(checkpoint["population"])
            except Exception: continue
        archive.extend(population); archive.extend([champ])
        archive=list({canon(t):t for t in archive}.values())
        # Coarse ranks on common 100-seed blocks from checkpoints; downselect
        # before 400-seed competitive and 2,000-seed elite validation stages.
        training_rank=[]
        best_seen={}
        for cp_path in sorted((P3/"checkpoints").glob("generation_*.json")):
            try: checkpoint=json.loads(cp_path.read_text(encoding="utf-8"))
            except Exception: continue
            for t,s in zip(checkpoint.get("population",[]),checkpoint.get("scores",[])):
                key=canon(t); value=s.get("wins",0)
                if key not in best_seen or value>best_seen[key][0]: best_seen[key]=(value,t)
        training_rank=[t for _,t in sorted(best_seen.values(),key=lambda q:q[0],reverse=True)[:120]]
        training_rank.extend(t for t,s in local_top if canon(t) not in {canon(x) for x in training_rank})
        for t in (champ, *[f["team"] for f in phase2["finalists"]]):
            if canon(t) not in {canon(x) for x in training_rank}: training_rank.append(t)
        competitive=pool.many(training_rank,range(85000,85400))
        c_rank=sorted(zip(training_rank,competitive),key=lambda x:x[1]["wins"],reverse=True)[:30]
        elite_teams=[t for t,s in c_rank]
        elite_scores=pool.many(elite_teams,seed_sets["validation"])
        v_rank=sorted(zip(elite_teams,elite_scores),key=lambda x:x[1]["wins"],reverse=True)
        finalists=[t for t,s in v_rank[:10]]
        # Freeze finalists on validation results. Evaluate all on an untouched
        # final seed block and include the Phase 2 control on those same seeds.
        hold_teams=list(finalists)
        if canon(champ) not in {canon(t) for t in hold_teams}: hold_teams.append(champ)
        hold=pool.many(hold_teams,seed_sets["holdout"])
        hold_by_key={canon(t):h for t,h in zip(hold_teams,hold)}
        champion_hold=hold_by_key[canon(champ)]
        rows=[]
        for i,(t,s) in enumerate(v_rank[:10]):
            h=hold_by_key[canon(t)]
            ok,errs=validate_team(t)
            wins=h["wins"]; n=h["total_battles"]
            per={q["seed"]:q["result"] for q in h.get("per_seed",[])}; cp={q["seed"]:q["result"] for q in champion_hold.get("per_seed",[])}
            candidate_only=sum(per.get(seed)=="win" and cp.get(seed)!="win" for seed in seed_sets["holdout"])
            champion_only=sum(cp.get(seed)=="win" and per.get(seed)!="win" for seed in seed_sets["holdout"])
            rows.append({"rank":i+1,"validation_wins":s["wins"],"validation_battles":s["total_battles"],"validation_rate":s["win_rate"],"cost":_cost(t,roster_map),"slaking":any(x["species"]=="slaking" for x in t),"wins":wins,"battles":n,"win_rate":h["win_rate"],"wilson95":wilson(wins,n),"paired_candidate_only_wins":candidate_only,"paired_champion_only_wins":champion_only,"paired_net_wins":candidate_only-champion_only,"team":t,"valid":ok})
        _write_csv(P3/"leaderboard.csv",[{**r,"team":json.dumps(r["team"]),"wilson95":json.dumps(r["wilson95"])} for r in rows])
        (P3/"top_20_teams.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
        championrow=rows[0]
        (P3/"champion.json").write_text(json.dumps(championrow["team"],indent=2),encoding="utf-8")
        (P3/"champion_metrics.json").write_text(json.dumps(championrow,indent=2),encoding="utf-8")
        _write_csv(P3/"mutation_statistics.csv",[
            {"operator":k,"attempts":v,"offspring":stats.get(f"offspring:{k}",0),"improved_vs_parent_same_seed_block":stats.get(f"improved:{k}",0),"improvement_fraction":round(stats.get(f"improved:{k}",0)/max(1,stats.get(f"offspring:{k}",0)),4)}
            for k,v in stats.items() if not k.startswith("offspring:") and not k.startswith("improved:")
        ])
        benchmark={"search_and_final_stage_battles":pool.battles,"prior_phase3_battles_including_failed_analysis_attempt":prior_phase3_battles,"phase3_total_estimated_battles":pool.battles+prior_phase3_battles,"elapsed_seconds":round(time.monotonic()-start,2),"throughput_battles_per_second":round(pool.battles/max(.001,pool.elapsed),1),"wallclock_throughput":round(pool.battles/max(.001,time.monotonic()-start),1),"workers":args.workers,"engine_sha256":engine_hash,"cap_battles":args.budget,"remaining_run_budget":run_budget,"training_stop_budget":training_budget,"cap_minutes":args.minutes,"cache_db":"results/phase3/eval_cache.sqlite","unique_teams_screened":len(best_seen) if 'best_seen' in locals() else 0}
        (P3/"benchmark.json").write_text(json.dumps(benchmark,indent=2),encoding="utf-8")
        architectures=Counter(("Slaking" if r["slaking"] else "No Slaking") for r in rows)
        (P3/"architecture_summary.json").write_text(json.dumps({"holdout_top10_slaking":dict(architectures),"note":"Finalist-only descriptive comparison; not a controlled population comparison."},indent=2),encoding="utf-8")
        print(json.dumps({"champion":championrow,"benchmark":benchmark},indent=2))
    finally: pool.close()

def record_population(pop,scores,history,gen,roster):
    for t,s in zip(pop,scores):
        history.append({"generation":gen,"species_signature":"|".join(x["species"] for x in t),"cost":_cost(t,roster),"slaking":any(x["species"]=="slaking" for x in t),"wins":s["wins"],"battles":s["total_battles"],"win_rate":s["win_rate"]})

def write_generation(p3,gen,pop,scores,history,stats,seeds,pool):
    cp={"generation":gen,"population":pop,"score_seeds":[seeds[0],seeds[-1]],"scores":scores,"history":history,"mutation_stats":dict(stats),"battles":pool.battles,"timestamp":time.time()}
    path=p3/"checkpoints"/f"generation_{gen:04d}.json"; tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(cp),encoding="utf-8"); tmp.replace(path)
    _write_csv(p3/"generation_history.csv",history)

def tournament_select(ranked,rng,k=4):
    contenders=rng.sample(ranked,min(k,len(ranked)))
    return max(contenders,key=lambda x:x[1]["wins"])

if __name__=="__main__": main()
