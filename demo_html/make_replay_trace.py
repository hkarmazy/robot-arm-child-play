import sys, json
from pathlib import Path
import numpy as np, torch
P5 = Path(__file__).resolve().parent.parent / "phase5_reach_memory"; sys.path.insert(0, str(P5))
import arm_reach_test as A
from reach_memory import ReachMemory, make_data, CM
import sessions as S
from ezarm import Reacher2DEnv

def reach(env, motor, true_xy, belief_xy, q):
    obs, info = env.reset(options={"target": tuple(true_xy), "qpos": q})
    path=[env.data.qpos.copy()]; done=False
    while not done:
        o = obs.copy(); o[8:10] = belief_xy; o[10:12] = belief_xy - o[6:8]
        obs, _, term, trunc, info = env.step(motor.act(o)); done = term or trunc
        path.append(env.data.qpos.copy())
    touched = info["reached_at"] is not None
    steps = env.max_steps if not touched else info["reached_at"]
    hand = true_xy if touched else env.fingertip
    return touched, steps, hand, env.data.qpos.copy(), np.array(path)

@torch.no_grad()
def play(model, D, b, motor, rng, maxr):
    env = Reacher2DEnv(); L = min(D["L"][b], maxr)
    q = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(*(0.9 * env.elbow_range))])
    h = torch.zeros(1, 256); model.reset_store(); out=[]; counts={}
    for r in range(L):
        x = torch.from_numpy(D["X"][b:b+1, r]); seen = torch.from_numpy(D["seen"][b:b+1, r]); true = D["true"][b, r]
        e, o, sc, belief = model.step(h, x, seen)
        bxy = belief[0].numpy()/CM
        touched, steps, hand, q, path = reach(env, motor, true/CM, bxy, q)
        toy=int(D["Y"][b,r]); counts[toy]=counts.get(toy,0)+1
        out.append(dict(toy=toy, visit=counts[toy], seen=[round(float(v),2) for v in D["seen"][b,r]], belief=[round(float(v),2) for v in belief[0].numpy()],
            touched=bool(touched), steps=int(steps), q=[[round(float(a),3),round(float(c),3)] for a,c in path[::3]]))
        h = model.update(h, e, seen, torch.tensor([float(touched)]), torch.from_numpy((hand*CM).astype(np.float32))[None],
                         torch.tensor([min(steps/100,1.0)],dtype=torch.float32), torch.tensor([True]))
    return out


from ezarm import toy_layout
motor = A.MLP.load(A.MOTOR); app = S.appearance(); res={}
runs = P5/"results/runs"
def load(name, mem):
    m=ReachMemory(memory=mem); m.load_state_dict(torch.load(runs/(name+".pt"))); m.eval(); return m
for cond,b in (("ez",3),):
    D = make_data(cond, 20, 70_000, app, np.random.default_rng(123), layout_base=950_000)
    if b is None:
        b=int(np.argmin(np.abs(np.array(D["L"])-65)))
    key=f"{cond}{b}"
    res[key]=dict(cond=cond, layout=[[round(float(v),2) for v in p] for p in toy_layout(n=32, seed=950_000+b)*CM],
      runs={nm: play(load(nm, "memoff" not in nm), D, b, motor, np.random.default_rng(b), 200) for nm in ("ez_n75_s1_memon","ez_n75_s1_memoff")})
    for nm,r in res[key]["runs"].items(): print(key, nm, len(r), np.mean([x["touched"] for x in r]))
json.dump(res, open("trace.json","w"), separators=(",",":"))
