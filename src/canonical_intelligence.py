"""Extract public engine mechanics and matchup intelligence for the nine confirmed species."""
from __future__ import annotations
import csv, json, itertools, sys
from pathlib import Path
from src.phase4_common import DATA, ENGINE_DIR, PHASE4, CANONICAL, ENGINE_HASH, json_atomic
from engine.data import is_move_supported
from engine.stats import calc_stats
from engine.damage import calculate_damage,is_ohko_move
from src.data_loader import legal_roster

FAMILIES=("public", "stab", "physical", "special", "mixed", "coverage", "reliable", "high_power", "priority_drain")
def _rows(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def generate(out:Path=PHASE4):
    out.mkdir(parents=True,exist_ok=True); roster=legal_roster(DATA); eligible=[r for r in roster if r["team_eligible"]]
    species_rows=[]; move_rows=[]; matchup_rows=[]; threat_rows=[]; sets={}
    public={x["species"]:x["moves"] for x in json.loads((ENGINE_DIR / "variants/public.json").read_text())["team"]}
    for s in CANONICAL:
        p=DATA.pokemon[s]; stats=calc_stats(p); legal=sorted(m for m in DATA.learnsets.get(s,set()) if m in DATA.moves and DATA.moves[m].learnable_in_gen4 and is_move_supported(DATA.moves[m]))
        species_rows.append({"species":s,"types":"/".join(p.types),"cost":p.cost,"base_hp":p.hp,"base_atk":p.attack,"base_def":p.defense,"base_spa":p.sp_atk,"base_spd":p.sp_def,"base_spe":p.speed,**{"battle_"+k:v for k,v in stats.items()},"legal_supported_move_count":len(legal),"engine_hash":ENGINE_HASH})
        for mid in legal:
            m=DATA.moves[mid];move_rows.append({"species":s,"move":mid,"name":m.name,"type":m.type,"category":m.category,"power":m.power,"accuracy":m.accuracy,"priority":m.priority,"drain":m.drain,"pp":m.pp,"hits":f"{m.min_hits or ''}-{m.max_hits or ''}","ohko":is_ohko_move(m),"learnset_methods":"|".join(DATA.learnset_details.get((s,mid),()))})
        # Score each legal move by expected official damage over all player-eligible types/stats.
        agg={mid:[] for mid in legal}
        for target in eligible:
            t=DATA.pokemon[target["species"]]; hp=target["hp"]
            best=0.0; details=[]; possible_ko=0; guaranteed_ko=0
            for mid in legal:
                m=DATA.moves[mid]
                if is_ohko_move(m): vals=[hp]*16; accuracy=.30
                else:
                    vals=[calculate_damage(p,t,m,DATA.type_chart,roll=r) for r in range(85,101)]
                    accuracy=(m.accuracy or 100)/100
                ev=sum(vals)/len(vals)*accuracy; agg[mid].append(ev/max(1,hp))
                if ev>best:best=ev
                possible_ko += int(max(vals,default=0)>=hp)
                guaranteed_ko += int(bool(vals) and min(vals)>=hp)
                details.append((ev,mid))
            target_speed=calc_stats(t)["spe"]
            matchup_rows.append({"attacker":s,"defender":target["species"],"best_move":max(details)[1] if details else "","best_expected_damage":round(max((x[0] for x in details),default=0),3),"best_damage_fraction":round(best/max(1,hp),5),"moves_possible_ko_on_damage_roll":possible_ko,"moves_guaranteed_ko_on_damage_roll":guaranteed_ko,"ko_threshold_note":"conditional on hit; single-hit range, accuracy excluded; OHKO's 30% accuracy is not guaranteed","attacker_speed":stats["spe"],"defender_speed":target_speed,"attacker_moves_first_by_base_speed":stats["spe"]>target_speed,"defender_cost":target["cost"]})
        rankings={mid:(sum(vals)/len(vals) if vals else 0) for mid,vals in agg.items()}
        movesets={}
        for family in FAMILIES:
            candidates=[]
            for mid in legal:
                m=DATA.moves[mid]
                sc=rankings[mid]
                if family=="physical" and m.category!="physical":continue
                if family=="special" and m.category!="special":continue
                if family=="stab" and m.type not in p.types:continue
                if family=="reliable" and (m.accuracy or 100)<95:continue
                if family=="high_power" and (m.power or 0)<70:continue
                if family=="priority" and (m.priority or 0)<=0 and (m.drain or 0)<=0:continue
                if family=="public":
                    if mid in public.get(s,[]):sc+=1000
                    else:sc=-100
                # modest diversity bonus for distinct types in each set
                candidates.append((sc,mid))
            chosen=[];types=set();cats=set()
            while candidates and len(chosen)<4:
                def score(item):
                    m=DATA.moves[item[1]]
                    return item[0]+(0.08 if m.type not in types else 0)+(0.025 if m.category not in cats else 0)
                best_item=max(candidates,key=score); candidates.remove(best_item);chosen.append(best_item[1]);types.add(DATA.moves[best_item[1]].type);cats.add(DATA.moves[best_item[1]].category)
            if len(chosen)==4:movesets[family]=chosen
        sets[s]={"species":s,"source_note":"public engine movesets where published; all other families are locally generated synthetic candidates","public_moveset":public.get(s),"families":movesets,"move_expected_damage_fraction_mean":rankings}
        top=sorted(rankings,key=rankings.get,reverse=True)[:8]
        threat_rows.append({"species":s,"top_moves":"|".join(top),"top_move_scores":"|".join(f"{x}:{rankings[x]:.4f}" for x in top),"physical_best":max((rankings[m] for m in legal if DATA.moves[m].category=="physical"),default=0),"special_best":max((rankings[m] for m in legal if DATA.moves[m].category=="special"),default=0),"speed":stats["spe"],"hp":stats["hp"]})
    _rows(out/"canonical_species.csv",species_rows);_rows(out/"canonical_legal_moves.csv",move_rows);_rows(out/"canonical_matchups.csv",matchup_rows);_rows(out/"canonical_threats.csv",threat_rows)
    json_atomic(out/"canonical_movesets.json",{"engine_hash":ENGINE_HASH,"families":FAMILIES,"species":sets})
    return {"species":len(species_rows),"species_moves":len(move_rows),"matchups":len(matchup_rows),"eligible_targets":len(eligible)}
if __name__=="__main__":print(generate())
