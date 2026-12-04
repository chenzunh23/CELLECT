import copy
import random
import numpy as np
import unittest
import torch
from utils.train_eval_utils import WarmupStepIterationLR
from utils.training_resume import gather_rng, training_state, restore_training


def build():
    model=torch.nn.Linear(3,2)
    optim=torch.optim.AdamW([{'params':list(model.parameters()),'name':'head'}],lr=.01)
    sched=WarmupStepIterationLR(optim,total_steps=8,warmup_steps=2,drop_steps=(5,7),drop_gamma=.1)
    return model,optim,sched


def update(model,optim,sched):
    x=torch.randn(4,3)*(random.random()+np.random.random())
    optim.zero_grad(set_to_none=True);model(x).square().mean().backward();optim.step();sched.step()


def test_full_resume_matches_uninterrupted_adam_and_rng(tmp_path):
    torch.manual_seed(3);random.seed(4);np.random.seed(5)
    model,optim,sched=build()
    for _ in range(3):update(model,optim,sched)
    payload=dict(model=copy.deepcopy(model.state_dict()),training_state=training_state(optim,sched,
        epoch=0,global_step=3,best_val=.5,rng_states=gather_rng(torch.device('cpu')),
        train_digest='fixed',loader_length=3,phase2_applied=False))
    path=tmp_path/'last.pt';torch.save(payload,path)
    for _ in range(3):update(model,optim,sched)
    saved=torch.load(path,weights_only=False);resumed,ro,rs=build();resumed.load_state_dict(saved['model'])
    progress=restore_training(saved['training_state'],ro,rs,device=torch.device('cpu'),train_digest='fixed',loader_length=3)
    assert progress==(1,3,.5,False)
    for _ in range(3):update(resumed,ro,rs)
    for a,b in zip(model.parameters(),resumed.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert sched.state_dict()==rs.state_dict()
    for a,b in zip(optim.state.values(),ro.state.values()):
        for key in ('step','exp_avg','exp_avg_sq'):torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


def test_resume_rejects_changed_schedule_and_data():
    _,o,s=build();state=training_state(o,s,epoch=0,global_step=0,best_val=1,
        rng_states=gather_rng(torch.device('cpu')),train_digest='fixed',loader_length=3,phase2_applied=False)
    with unittest.TestCase().assertRaisesRegex(ValueError,'same ordered'):
        restore_training(state,o,s,device=torch.device('cpu'),train_digest='other',loader_length=3)
    s.total_steps=9
    with unittest.TestCase().assertRaisesRegex(ValueError,'schedule mismatch'):
        restore_training(state,o,s,device=torch.device('cpu'),train_digest='fixed',loader_length=3)

if __name__=='__main__':
    from pathlib import Path
    import tempfile
    with tempfile.TemporaryDirectory() as d:test_full_resume_matches_uninterrupted_adam_and_rng(Path(d))
    test_resume_rejects_changed_schedule_and_data()
    print('2 checkpoint tests passed')
