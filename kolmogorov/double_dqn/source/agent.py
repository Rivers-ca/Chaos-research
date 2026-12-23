"""Double DQN adapted from Rivers Calareso's Lorenz DeepQLearning.py.
Preserves the online/target Bellman update, uniform replay, Huber loss,
Adam, tanh MLP and gradient clipping; dimensions and vector actions are generic.
"""
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class AgentConfig:
    obs_dim: int
    n_actions: int
    gamma: float
    seed: int
    hidden: int = 64
    lr: float = 3e-4
    capacity: int = 100_000
    warmup: int = 2_048
    batch: int = 128
    epsilon_decay: int = 70_000
    epsilon_final: float = .05
    target_every: int = 500  # optimizer updates, not transitions
    gradient_clip: float = 10.

class DoubleDQN:
    def __init__(self, cfg, center, scale, action_table):
        self.cfg = cfg
        if cfg.obs_dim < 1 or cfg.n_actions < 2 or not 0 <= cfg.gamma <= 1:
            raise ValueError("bad agent dimensions or discount")
        self.center = np.asarray(center, np.float32)
        self.scale = np.asarray(scale, np.float32)
        self.actions = np.asarray(action_table, np.float64)
        assert self.center.shape == self.scale.shape == (cfg.obs_dim,)
        assert np.isfinite(self.center).all() and np.isfinite(self.scale).all()
        assert (self.scale > 0).all() and self.actions.shape == (cfg.n_actions, 4)
        assert np.all(self.actions[0] == 0)
        self.preference = np.argsort(np.sum(self.actions**2, axis=1), kind="stable")
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.replay_rng = np.random.default_rng(cfg.seed + 1)
        def network():
            return nn.Sequential(nn.Linear(cfg.obs_dim,cfg.hidden),nn.Tanh(),
                                 nn.Linear(cfg.hidden,cfg.hidden),nn.Tanh(),
                                 nn.Linear(cfg.hidden,cfg.n_actions))
        self.online, self.target = network(), network()
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.s = np.zeros((cfg.capacity,cfg.obs_dim),np.float32)
        self.sn = np.zeros_like(self.s)
        self.a = np.zeros(cfg.capacity,np.int64)
        self.r = np.zeros(cfg.capacity,np.float32)
        self.done = np.zeros(cfg.capacity,np.float32)
        self.pos = self.size = self.transitions = self.updates = 0

    def normalize(self, obs):
        x = np.asarray(obs,np.float32)
        if x.shape[-1] != self.cfg.obs_dim or not np.isfinite(x).all():
            raise ValueError("invalid observation")
        # No clipping: preserve extreme states and log feature ranges separately.
        return (x-self.center)/self.scale

    @property
    def epsilon(self):
        p=min(1,max(0,(self.transitions-self.cfg.warmup)/self.cfg.epsilon_decay))
        return 1-p*(1-self.cfg.epsilon_final)

    def argmax(self,q):
        order=torch.as_tensor(self.preference,device=q.device)
        return order[q.index_select(-1,order).argmax(-1)]

    def select(self,obs,training=False):
        with torch.no_grad():
            a=self.argmax(self.online(torch.as_tensor(self.normalize(obs)))).numpy()
        if training:
            mask=self.rng.random(a.shape)<self.epsilon
            # Equal radial exploration distribution across geometry variants.
            norms=np.round(np.linalg.norm(self.actions,axis=1),12)
            radii=np.unique(norms[norms>0])
            drawn=self.rng.choice(radii,size=a.shape)
            random_action=np.zeros(a.shape,dtype=int)
            for r in radii:
                ids=drawn==r
                random_action[ids]=self.rng.choice(np.flatnonzero(norms==r),size=int(ids.sum()))
            random_action[self.rng.random(a.shape)<1/9]=0
            a=np.where(mask,random_action,a)
        return a

    def observe_batch(self,s,a,r,sn,terminal):
        s,sn=self.normalize(s),self.normalize(sn)
        a=np.asarray(a); r=np.asarray(r); terminal=np.asarray(terminal)
        n=len(a)
        assert s.shape==sn.shape==(n,self.cfg.obs_dim) and r.shape==terminal.shape==(n,)
        assert np.isfinite(r).all() and np.all((a>=0)&(a<self.cfg.n_actions))
        assert np.all((terminal==0)|(terminal==1))
        idx=(self.pos+np.arange(n))%self.cfg.capacity
        self.s[idx],self.sn[idx],self.a[idx],self.r[idx],self.done[idx]=s,sn,a,r,terminal
        self.pos=(self.pos+n)%self.cfg.capacity
        self.size=min(self.cfg.capacity,self.size+n)
        self.transitions+=n

    def update(self):
        if self.size<max(self.cfg.warmup,self.cfg.batch): return None
        i=self.replay_rng.choice(self.size,self.cfg.batch,replace=False)
        s,sn=torch.from_numpy(self.s[i]),torch.from_numpy(self.sn[i])
        a=torch.from_numpy(self.a[i])
        r,done=torch.from_numpy(self.r[i]),torch.from_numpy(self.done[i])
        q=self.online(s).gather(1,a[:,None]).squeeze(1)
        with torch.no_grad():
            an=self.argmax(self.online(sn))
            y=r+self.cfg.gamma*(1-done)*self.target(sn).gather(1,an[:,None]).squeeze(1)
        loss=F.smooth_l1_loss(q,y)
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite Bellman loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.gradient_clip)
        if not torch.isfinite(norm): raise FloatingPointError("nonfinite gradient")
        self.optimizer.step()
        self.updates+=1
        if self.updates%self.cfg.target_every==0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach()), float(norm), float(q.detach().mean())

    def state(self,full=True):
        d=dict(config=asdict(self.cfg),center=self.center,scale=self.scale,actions=self.actions,
               online=self.online.state_dict(),target=self.target.state_dict(),
               optimizer=self.optimizer.state_dict(),transitions=self.transitions,updates=self.updates,
               rng=self.rng.bit_generator.state,replay_rng=self.replay_rng.bit_generator.state,
               torch_rng=torch.get_rng_state())
        if full:
            d.update(replay={k:getattr(self,k) for k in ("s","sn","a","r","done")},
                     pos=self.pos,size=self.size)
        return d

    @classmethod
    def from_state(cls,d,full=False):
        obj=cls(AgentConfig(**d["config"]),d["center"],d["scale"],d["actions"])
        obj.online.load_state_dict(d["online"]); obj.target.load_state_dict(d["target"])
        obj.optimizer.load_state_dict(d["optimizer"])
        obj.transitions=d["transitions"]; obj.updates=d["updates"]
        obj.rng.bit_generator.state=d["rng"]; obj.replay_rng.bit_generator.state=d["replay_rng"]
        torch.set_rng_state(d["torch_rng"])
        if full:
            for k,v in d["replay"].items(): setattr(obj,k,v.copy())
            obj.pos=d["pos"]; obj.size=d["size"]
        return obj
