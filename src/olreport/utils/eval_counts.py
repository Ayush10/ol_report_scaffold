class EvalCounter:
    def __init__(self): self.grad_evals = 0; self.func_evals = 0
    def inc_grad(self, n=1): self.grad_evals += int(n)
    def inc_func(self, n=1): self.func_evals += int(n)
    def as_dict(self): return {"grad_evals": self.grad_evals, "func_evals": self.func_evals}
