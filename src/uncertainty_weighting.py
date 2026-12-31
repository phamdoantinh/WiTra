"""Task-loss weighting: bundled LibMTL uncertainty weighting (UW), optionally with PCGrad, or equal weights."""
import inspect
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / 'LibMTL'
UW_SOURCE = VENDOR / 'LibMTL' / 'weighting' / 'UW.py'
if not UW_SOURCE.is_file():
    raise FileNotFoundError(f'Bundled LibMTL UW is missing: {UW_SOURCE}')
sys.path.insert(0, str(VENDOR))
from LibMTL.weighting import UW, PCGrad

if Path(inspect.getfile(UW)).resolve() != UW_SOURCE.resolve():
    raise RuntimeError('A different LibMTL is already imported. Use the bundled source in a fresh Python process.')

BACKEND = 'LibMTL.UW'
UPSTREAM_COMMIT = '4336804847eaa5e0b924b743d76beec7ac3fdc97'


class WiTraUW(UW):
    """LibMTL UW with the revision's explicitly active task list."""
    def __init__(self, active_tasks, device):
        super().__init__()
        if not active_tasks or len(set(active_tasks)) != len(active_tasks):
            raise ValueError('UW requires a nonempty unique active task list')
        self.task_name = list(active_tasks)
        self.task_num = len(self.task_name)
        self.device = torch.device(device)
        self.init_param()


class UWPCGrad(PCGrad):
    """PCGrad on every parameter that several tasks update (encoder and floor head).

    Its inputs are the UW-weighted task losses; coordinate and building heads keep
    their ordinary gradients.
    """
    def __init__(self, active_tasks, model, device):
        super().__init__()
        self.task_name = list(active_tasks)
        self.task_num = len(self.task_name)
        self.device = torch.device(device)
        self.rep_grad = False
        self.loss_scale = nn.Parameter(torch.tensor([-0.5] * self.task_num, device=self.device))
        # Stored outside the module registry, so that state_dict holds the scales only.
        self.__dict__['_shared'] = tuple(p for n, p in model.named_parameters()
                                         if not n.startswith(('multihead.coord_head.', 'multihead.building_head.')))

    def get_share_params(self):
        return self._shared

    def zero_grad_share_params(self):
        for p in self._shared:
            if p.grad is not None:
                p.grad.zero_()

    def _grad2vec(self):
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1) for p in self._shared])

    def backward(self, losses, **kwargs):
        return super().backward(losses / (2 * self.loss_scale.exp()) + self.loss_scale / 2)


def create_weighting(config, device, model):
    """None means equal weights."""
    if config['uw_initial_log_scale'] != -0.5:
        raise ValueError('This runner supports the bundled LibMTL UW initialization only')
    if config['loss_weighting'] == 'equal':
        return None
    if config['projection'] == 'pcgrad':
        return UWPCGrad(config['active_tasks'], model, device)
    return WiTraUW(config['active_tasks'], device)


def validate_checkpoint_weighting(checkpoint, config):
    scales = checkpoint.get('uw_log_scales')
    state = checkpoint.get('weighting_state_dict')
    if config['loss_weighting'] == 'equal':
        if scales is not None or state is not None:
            raise ValueError('Equal-weight checkpoint unexpectedly contains UW state')
        return
    if not isinstance(state, dict) or set(state) != {'loss_scale'}:
        raise ValueError('Checkpoint missing actual LibMTL UW state')
    value = state['loss_scale']
    if not isinstance(value, torch.Tensor) or value.shape != (len(config['active_tasks']),) or not torch.isfinite(value).all():
        raise ValueError('Invalid LibMTL UW scale state')
    if not isinstance(scales, torch.Tensor) or not torch.equal(value.cpu(), scales.cpu()):
        raise ValueError('Checkpoint UW scales disagree with LibMTL state')
