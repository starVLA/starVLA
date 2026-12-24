"""AdamW on FP32 host shards, transferring the local gradient in bounded chunks."""

import math

import torch


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


class StreamedAdamW:
    def __init__(self, parameters, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8, chunk=4 * 1024**2):
        self.parameters = list(parameters)
        self.masters = [local(p).detach().to("cpu", dtype=torch.float32, copy=True) for p in self.parameters]
        self.states = [None] * len(self.masters)
        self.betas = betas
        self.weight_decay = weight_decay
        self.eps = eps
        self.chunk = chunk

    @torch.no_grad()
    def step(self, lr, clip):
        """Apply a globally clipped update and release each gradient after copying its updated weights."""
        beta1, beta2 = self.betas
        changed = False
        for index, (param, master) in enumerate(zip(self.parameters, self.masters, strict=True)):
            if param.grad is None:
                continue
            if not master.numel():
                param.grad = None
                continue
            if self.states[index] is None:
                self.states[index] = [0, torch.zeros_like(master), torch.zeros_like(master)]
            state = self.states[index]
            state[0] += 1
            step, first_moment, second_moment = state
            correction1 = 1 - beta1**step
            correction2 = math.sqrt(1 - beta2**step)
            grad = local(param.grad)
            target = local(param)
            if not all(t.is_contiguous() for t in (grad, target, master, first_moment, second_moment)):
                raise ValueError("Optimizer shards must be contiguous")
            weight, gradient, destination = master.view(-1), grad.view(-1), target.view(-1)
            first, second = first_moment.view(-1), second_moment.view(-1)
            for start in range(0, weight.numel(), self.chunk):
                span = slice(start, start + self.chunk)
                current = weight[span]
                grad_cpu = gradient[span].to("cpu", dtype=torch.float32, copy=True).mul_(clip)
                m, v = first[span], second[span]
                current.mul_(1 - lr * self.weight_decay)
                m.lerp_(grad_cpu, 1 - beta1)
                v.mul_(beta2).addcmul_(grad_cpu, grad_cpu, value=1 - beta2)
                current.addcdiv_(m, v.sqrt().div_(correction2).add_(self.eps), value=-lr / correction1)
                updated = current.to(device=target.device, dtype=target.dtype)
                if lr and not changed:
                    changed = bool((destination[span] != updated).any().item())
                destination[span].copy_(updated)
            param.grad = None
        return changed

    def state_dict(self):
        # Checkpoints store the FP32 master weights separately from the Adam moments.
        return {"states": self.states}

    def load_state_dict(self, state):
        if len(state["states"]) != len(self.states):
            raise ValueError("Optimizer state and model have different numbers of parameter shards")
        self.states = state["states"]
