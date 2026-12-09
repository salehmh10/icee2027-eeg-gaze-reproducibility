"""Keras Adam's epsilon-hat placement for the ported reference CNNs."""
import math
import torch


class KerasAdam(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-7):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            group['iterations'] = group.get('iterations', 0) + 1
            iteration = group['iterations']
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError('Dense Keras Adam only')
                state = self.state[parameter]
                if not state:
                    state.update(m=torch.zeros_like(parameter), v=torch.zeros_like(parameter))
                state['m'].add_(gradient-state['m'], alpha=1-beta1)
                state['v'].add_(gradient.square()-state['v'], alpha=1-beta2)
                alpha = group['lr']*math.sqrt(1-beta2**iteration)/(1-beta1**iteration)
                parameter.addcdiv_(state['m'], state['v'].sqrt().add_(group['eps']), value=-alpha)
        return loss
