import numpy as np, torch, math, random
def _perturb(x, scale=0.01, kind="gaussian", bounds=None):
    step = torch.randn_like(x) * scale if kind=="gaussian" else (torch.rand_like(x)*2-1)*scale
    y = x + step
    if bounds is not None:
        lo, hi = float(bounds[0]), float(bounds[1]); y = torch.clamp(y, lo, hi)
    return y
def run_rhc(obj, init_vec, settings, max_evals):
    x = init_vec.clone(); best = obj.evaluate(x); best_x = x.clone()
    plateau = int(settings["rhc"]["plateau"]); step_scale = float(settings.get("step_scale", 0.01))
    step_cooling = float(settings["rhc"].get("step_cooling", 0.99)); restarts = int(settings["rhc"].get("restarts", 3))
    bounds = settings.get("bounds", None); kind = settings.get("perturbation", "gaussian")
    history = {"iters": [], "best_so_far": [], "best_val": None, "best_vector": None, "fail_rate": 0.0}
    trials = 0; fails = 0
    for _ in range(restarts+1):
        no_improve = 0
        while obj.func_evals < max_evals and no_improve < plateau:
            y = _perturb(x, scale=step_scale, kind=kind, bounds=bounds); val = obj.evaluate(y); trials += 1
            if val < best: best = val; best_x = y.clone(); x = y; no_improve = 0
            else: no_improve += 1; fails += 1
            history["iters"].append(int(obj.func_evals)); history["best_so_far"].append(float(best))
        x = best_x + torch.randn_like(best_x) * step_scale; step_scale *= step_cooling
    history["best_val"] = float(best); history["best_vector"] = best_x.cpu().numpy().tolist(); history["fail_rate"] = float(fails / max(1, trials))
    return history
def run_sa(obj, init_vec, settings, max_evals):
    x = init_vec.clone(); best = obj.evaluate(x); best_x = x.clone()
    T = float(settings["sa"]["init_temp"]); alpha = float(settings["sa"]["cooling"]);
    step_scale = float(settings.get("step_scale", 0.01)); bounds = settings.get("bounds", None); kind = settings.get("perturbation", "gaussian")
    history = {"iters": [], "best_so_far": [], "best_val": None, "best_vector": None, "accept_rate": 0.0}; accepts = 0; trials = 0
    while obj.func_evals < max_evals:
        y = _perturb(x, scale=step_scale, kind=kind, bounds=bounds); vy = obj.evaluate(y); trials += 1
        if vy < best or math.exp((best - vy) / max(1e-8, T)) > random.random():
            x = y; accepts += 1
            if vy < best: best = vy; best_x = y.clone()
        T *= alpha; history["iters"].append(int(obj.func_evals)); history["best_so_far"].append(float(best))
    history["best_val"] = float(best); history["best_vector"] = best_x.cpu().numpy().tolist(); history["accept_rate"] = float(accepts / max(1, trials))
    return history
def run_ga(obj, init_vec, settings, max_evals):
    dim = init_vec.numel(); pop = int(settings["ga"]["population"]); elite = int(settings["ga"]["elite"]); k = int(settings["ga"]["tournament_k"])
    cx = float(settings["ga"]["crossover_rate"]); mut = float(settings["ga"]["mutation_rate"]); gens = int(settings["ga"]["generations"])
    step_scale = float(settings.get("step_scale", 0.01)); bounds = settings.get("bounds", None); kind = settings.get("perturbation", "gaussian")
    P = [init_vec + torch.randn_like(init_vec) * step_scale for _ in range(pop)]
    def fitness(vec): return -obj.evaluate(vec)
    history = {"iters": [], "best_so_far": [], "best_val": None, "best_vector": None}; best = float("inf"); best_x = init_vec.clone()
    for _ in range(gens):
        scores = [fitness(v) for v in P]; idx = int(np.argmax(scores))
        if -scores[idx] < best: best = -scores[idx]; best_x = P[idx].clone()
        history["iters"].append(int(obj.func_evals)); history["best_so_far"].append(float(best))
        if obj.func_evals >= max_evals: break
        def tour():
            cand = np.random.choice(len(P), size=k, replace=False); best_i = cand[np.argmax([scores[i] for i in cand])]; return P[best_i].clone()
        nextP = []; elites = sorted(range(len(P)), key=lambda i: scores[i], reverse=True)[:elite]
        for i in elites: nextP.append(P[i].clone())
        while len(nextP) < pop:
            a, b = tour(), tour()
            if np.random.rand() < cx:
                cut = np.random.randint(1, dim); child = torch.cat([a[:cut], b[cut:]], dim=0)
            else: child = a.clone()
            if np.random.rand() < mut:
                child = child + (torch.randn_like(child) * step_scale if kind=="gaussian" else (torch.rand_like(child)*2-1)*step_scale)
            if bounds is not None: lo, hi = float(bounds[0]), float(bounds[1]); child.clamp_(lo, hi)
            nextP.append(child)
        P = nextP[:pop]
        if obj.func_evals >= max_evals: break
    history["best_val"] = float(best); history["best_vector"] = best_x.cpu().numpy().tolist(); return history
