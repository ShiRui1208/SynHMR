from tqdm import tqdm
from collections import defaultdict

import wandb
import numpy as np
import torch
import torch.nn as nn


class Crafter(nn.Module):
    """Move each batch to the device used by the regression model."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def todevice(self, x):
        if isinstance(x, dict):
            return {k: self.todevice(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [self.todevice(v) for v in x]
        if torch.is_tensor(x):
            return x.contiguous().to(next(self.net.parameters()).device, non_blocking=True)
        return x


class Trainer(Crafter):
    def __init__(self, net, loader, loss, optimizer):
        Crafter.__init__(self, net)
        self.loader = loader
        self.loss_func = loss
        self.optimizer = optimizer

    def __call__(self, epoch, train=True, test=False, visual=False):

        if train and test:
            raise ValueError('Test mode requires train=False')
        self.train(train)
        key = 'Train' if train else ('Test' if test else 'Valid')
        loader = self.loader[key]
        totals = defaultdict(float)
        count = 0
        rotmats, gt_poses, vertices = [], [], []
        if visual:
            from modules.smpl import get_smpl_vertices

        bar = tqdm(loader, desc=f'{key} {epoch:02d}', ncols=110)
        for step, inputs in enumerate(bar, start=1):
            if inputs is None:
                raise ValueError(f'Empty batch at {key} step {step}')
            batch_size = len(inputs['pose'])
            inputs = self.todevice(inputs)
            if train:
                self.optimizer.zero_grad()
                details = self.forward_backward(inputs)
                self.optimizer.step()
            else:
                with torch.no_grad():
                    output, details = self.forward_val(inputs)
                    rotations = output['pred_rotmats']
                    rotmats.append(rotations.cpu().numpy())
                    gt_poses.append(inputs['pose'].cpu().numpy())
                    if visual:
                        mesh = get_smpl_vertices(output['trans'], rotations, output['betas'],
                                                 self.loss_func.smpl)
                        vertices.extend(mesh.cpu().numpy())

            # Each loss is a batch mean. Weight short final batches by their actual size.
            count += batch_size
            for name, value in details.items():
                scalar = float(value.detach()) if torch.is_tensor(value) else float(value)
                if not np.isfinite(scalar):
                    raise FloatingPointError(f'Non-finite {name} at {key} step {step}')
                totals[name] += scalar * batch_size
            bar.set_postfix(loss=f"{totals['loss'] / count:.6f}", refresh=False)

            if train and ((epoch == 1 and step == 1) or step % wandb.config.log_interval == 0):
                logs = {k: v / count for k, v in totals.items()}
                logs['lr'] = self.optimizer.param_groups[0]['lr']
                logs['global_step'] = (epoch - 1) * len(loader.dataset) + count
                wandb.log(logs)

        if count == 0:
            raise ValueError(f'{key} loader produced no frames')
        final_loss = {k: v / count for k, v in totals.items()}
        if train:
            return final_loss
        result = (final_loss, np.concatenate(rotmats), np.concatenate(gt_poses))
        return result + (vertices,) if visual else result

    def forward_backward(self, inputs):
        raise NotImplementedError()

    def forward_val(self, inputs):
        raise NotImplementedError()
