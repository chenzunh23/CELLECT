"""Optional epoch-boundary optimizer/scheduler/RNG checkpoints (all DDP ranks)."""
from __future__ import annotations
import hashlib
import random
import numpy as np
import torch
import torch.distributed as dist


def load_cellect_checkpoint(path):
    """Load a trusted CELLECT checkpoint, including legacy NumPy RNG state."""
    # Full checkpoints store np.random.get_state(), whose ndarray needs pickle
    # globals rejected by PyTorch's weights-only unpickler. Never load an
    # untrusted checkpoint here. The CLI already trusts these model files.
    return torch.load(path, map_location='cpu', weights_only=False)


def records_digest(records):
    return hashlib.sha256('\n'.join(str(r.name) for r in records).encode()).hexdigest()


def capture_rng(device):
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if device.type == 'cuda':
        state['cuda'] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state and device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'].cpu(), device)


def gather_rng(device):
    local = capture_rng(device)
    if not dist.is_available() or not dist.is_initialized():
        return [local]
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, local)
    return states


def training_state(optimizer, scheduler, *, epoch, global_step, best_val, rng_states,
                   train_digest, loader_length, phase2_applied):
    return dict(version=1, boundary='epoch_end', next_epoch=int(epoch)+1,
                optimizer_class=type(optimizer).__name__,
                parameter_shapes=[[tuple(p.shape) for p in g['params']] for g in optimizer.param_groups],
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
                global_step=int(global_step), best_val=float(best_val), rng_states=rng_states,
                world_size=len(rng_states), train_digest=train_digest,
                loader_length=int(loader_length), phase2_applied=bool(phase2_applied))


def restore_training(state, optimizer, scheduler, *, device, train_digest, loader_length):
    if state.get('version') != 1 or state.get('boundary') != 'epoch_end':
        raise ValueError('Unsupported training-state checkpoint; expected completed epoch boundary')
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if state['world_size'] != world:
        raise ValueError('Full resume requires the original DDP world size')
    if state['train_digest'] != train_digest or state['loader_length'] != loader_length:
        raise ValueError('Full resume requires the same ordered training records and batches per epoch')
    if (scheduler is None) != (state['scheduler'] is None):
        raise ValueError('Resume scheduler type does not match')
    if scheduler is not None and scheduler.state_dict().get('type') != state['scheduler'].get('type'):
        raise ValueError('Resume scheduler type does not match the checkpoint')
    if scheduler is not None and 'total_steps' in state['scheduler']:
        # Epoch count is the ORIGINAL total budget, not additional epochs.
        expected = scheduler.state_dict()
        for key in ('total_steps', 'warmup_steps', 'drop_steps', 'drop_gamma'):
            if expected[key] != state['scheduler'][key]:
                raise ValueError(f'Resume schedule mismatch: {key}; keep original EPOCHS/LR schedule')
    if state.get('optimizer_class') != type(optimizer).__name__:
        raise ValueError('Resume optimizer type does not match')
    shapes=[[tuple(p.shape) for p in g['params']] for g in optimizer.param_groups]
    if shapes != state.get('parameter_shapes'):
        raise ValueError('Resume parameter groups/shapes do not match')
    optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(state['scheduler'])
    restore_rng(state['rng_states'][rank], device)
    return int(state['next_epoch']), int(state['global_step']), float(state['best_val']), bool(state['phase2_applied'])


def atomic_save(payload, path):
    """Keep the previous completed checkpoint if writing the new one is interrupted."""
    from pathlib import Path
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    try:
        torch.save(payload,temporary)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
