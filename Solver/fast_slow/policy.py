"""Counterfactual gain regression and optional two-step masked PPO on frozen responses."""
from copy import copy
from dataclasses import asdict
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .core import ACTIONS, STOP, Config, State, loss

FEATURES = 18


class Policy(nn.Module):
    def __init__(self, graph=False, width=48):
        super().__init__()
        self.graph = graph
        self.encoder = nn.Sequential(nn.Linear(FEATURES, width), nn.ReLU())
        # Edge messages incident on each of the four panels are pooled separately.
        incidence = [[float(panel in (i, j)) for i, j, _ in ACTIONS] for panel in range(1, 5)]
        self.register_buffer("incidence", torch.tensor(incidence))
        self.register_buffer("endpoints", torch.tensor([(i-1, j-1, k-1) for i, j, k in ACTIONS]))
        self.messages = nn.ModuleList(nn.Linear(4*width, width) for _ in range(2 if graph else 0))
        self.actor = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.critic = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, features):
        hidden = self.encoder(features)
        for layer in self.messages:
            nodes = (self.incidence / self.incidence.sum(-1, keepdim=True)) @ hidden
            i, j, k = self.endpoints.unbind(-1)
            reference = nodes[..., k.clamp_min(0), :] * (k >= 0).unsqueeze(-1)
            hidden = torch.relu(layer(torch.cat([hidden, nodes[..., i, :], nodes[..., j, :], reference], -1)))
        gains = self.actor(hidden).squeeze(-1)
        gains = gains.masked_fill(features[..., 14].bool(), -1e8)
        # STOP has zero gain by definition.
        return torch.cat([gains, torch.zeros_like(gains[..., :1])], -1), self.critic(hidden.mean(-2)).squeeze(-1)

    @torch.no_grad()
    def choose(self, state, remaining):
        logits, _ = self(torch.from_numpy(state.features(remaining)))
        action = int(logits.argmax())
        return action if logits[action] > 0 else STOP


def state_for(row, config):
    return State(row["fast"]["order"], row["ocr"], config)


def calibrated_config(rows, labels, beta, cost_weight):
    temperatures = []
    medians = []
    for with_reference in (False, True):
        observations = [(action, row, row["queries"][a]) for row in rows
                        for a, action in enumerate(ACTIONS) if bool(action[2]) == with_reference]
        durations = [r["seconds"] for _, _, r in observations]
        medians.append(max(1e-6, float(np.median(durations))))
        signed = []
        for (i, j, _), row, response in observations:
            if response["log_odds"] is not None:
                order = labels[row["puzzle_id"]]
                signed.append(response["log_odds"] * (1 if order.index(i) < order.index(j) else -1))
        if not signed:
            raise ValueError("No valid calibration observations for query type")
        logits = np.asarray(signed)
        temperatures.append(min((.5, 1., 2., 4., 8.), key=lambda t: np.logaddexp(0, -logits/t).mean()))
    return Config(beta, cost_weight, (1., medians[1]/medians[0]), tuple(temperatures))


def gain_data(rows, labels, config, seed):
    rng = random.Random(seed)
    x, y, masks = [], [], []
    for row in rows:
        target = labels[row["puzzle_id"]]
        initial = state_for(row, config)
        states = [(initial, 2), (initial, 1)]
        for action in rng.sample(range(STOP), 4):
            state = copy(initial)
            state.update(action, row["queries"][action])
            states.append((state, 1))
        for state, remaining in states:
            baseline = loss(state.order, target)
            gains = np.zeros(STOP, dtype=np.float32)
            mask = np.ones(STOP, dtype=bool)
            for action in range(STOP):
                if action in state.used:
                    mask[action] = False
                    continue
                child = copy(state)
                child.update(action, row["queries"][action])
                gains[action] = baseline - loss(child.order, target) - config.cost_weight*config.cost(action)
            x.append(state.features(remaining))
            y.append(gains)
            masks.append(mask)
    return tuple(torch.from_numpy(np.stack(v)) for v in (x, y, masks))


def ppo_epoch(model, optimizer, rows, labels, config, batch_size):
    # Freeze behavior logits and values for the whole collection, then clip policy ratios.
    transitions = []
    with torch.no_grad():
        for row in rows:
            state = state_for(row, config)
            target = labels[row["puzzle_id"]]
            episode = []
            for remaining in (2, 1):
                x = torch.from_numpy(state.features(remaining))
                logits, value = model(x)
                dist = Categorical(logits=logits)
                action = dist.sample()
                a = action.item()
                reward = 0.
                if a != STOP:
                    before = loss(state.order, target)
                    state.update(a, row["queries"][a])
                    reward = before - loss(state.order, target) - config.cost_weight*config.cost(a)
                episode.append((x, action, dist.log_prob(action), value, reward))
                if a == STOP:
                    break
            total = 0.
            for x, a, logp, value, reward in reversed(episode):
                total += reward
                transitions.append((x, a, logp, value, x.new_tensor(total)))
    x, actions, old_logp, values, returns = map(torch.stack, zip(*transitions))
    advantages = returns - values
    for _ in range(3):
        for idx in torch.randperm(len(x)).split(batch_size):
            logits, estimates = model(x[idx])
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(actions[idx]) - old_logp[idx]).exp()
            adv = advantages[idx]
            objective = -torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean()
            objective += .5*(estimates-returns[idx]).square().mean() - .002*dist.entropy().mean()
            optimizer.zero_grad()
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()


def fit_policy(args, rows, labels, config, signature):
    torch.manual_seed(args.seed)
    x, y, masks = gain_data(rows, labels, config, args.seed)
    model = Policy(args.graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.
        for idx in torch.randperm(len(x)).split(args.batch_size):
            scores, _ = model(x[idx])
            delta = (scores[:, :STOP] - y[idx])[masks[idx]]
            objective = delta.square().mean()
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            total += objective.item()*len(idx)
        print(f"gain epoch {epoch+1}: mse={total/len(x):.6f}", flush=True)
    for _ in range(args.ppo_epochs):
        ppo_epoch(model, optimizer, rows, labels, config, args.batch_size)
    torch.save({"weights": model.state_dict(), "config": asdict(config), "graph": args.graph,
                "signature": signature}, args.out)


def restore(path, signature):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["signature"] != signature:
        raise ValueError("Policy and observation model/settings differ")
    model = Policy(ckpt["graph"])
    model.load_state_dict(ckpt["weights"])
    return model.eval(), Config(**ckpt["config"])
