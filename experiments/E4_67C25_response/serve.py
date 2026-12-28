"""Load C25 weights and query a single movement, without reading evaluation labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C24_reader import serve as previous
from experiments.E4_67C24_reader.review import Reply
from wms.safemove import require
from . import fit
from .network import posterior


class Review:
    """Only the controller can act on a physical proof. A miss cannot authorize travel."""
    @torch.no_grad()
    def __init__(self, model, x):
        require(x['mask'].shape[:2] == (1, 1), 'one request')
        self.model = model
        self.allowed = x['mask'].clone()
        self.r, self.q, self.state = model(**x)
        require(torch.isfinite(self.r).all() and torch.isfinite(self.q).all(), 'scores')
        self.paid = torch.zeros_like(self.allowed)
        self.miss = torch.zeros_like(self.allowed)
        self.refuted = torch.zeros_like(self.allowed)
        self.proved = False
        self.pending = None

    @torch.no_grad()
    def request(self):
        require(self.pending is None, 'reply required')
        can = self.allowed & ~self.paid
        if self.proved or self.paid.sum() >= 2 or not can.any():
            return None
        q = self.model.conditional(self.q, self.state, self.miss)
        require(torch.isfinite(q).all(), 'conditional scores')
        index = int(q.masked_fill(~can, -torch.inf).argmax())
        self.pending = (index, q[..., index])
        return index, float(q[..., index].sigmoid().item())

    def accept(self, index, reply):
        require(isinstance(reply, Reply) and self.pending is not None and index == self.pending[0],
                'unrequested site or invalid reply')
        self.paid[..., index] = True
        if reply in (Reply.CHECKED_MISS, Reply.REFUTED):
            # Use only the verified local miss, not absence of a full obstacle.
            self.miss[..., index] = True
            self.r = posterior(self.r, self.pending[1])
            self.refuted[..., index] = reply is Reply.REFUTED
        if reply is Reply.PROVED:
            self.proved = True
        self.pending = None

    def risk(self):
        return float(self.r.sigmoid().item())


def one(args):
    fit.train.settings('cpu')
    rec = fit.c.old.check(args.model, args.pin)
    require(rec['panel'] == args.panel and digest(args.model/'training.json') == rec['training'],
            'model identity')
    i = args.history
    if args.panel == 'cf':
        require((args.action is None) != (args.dxz is None), 'one movement')
        x, ids = previous.dynamic_input(args.field, args.bank, i, args.action, args.dxz)
        tag = args.mode
    else:
        require(0 <= i < 168 and 0 <= args.action < 6, 'C5 movement')
        x_all, meta = fit.observations(args.cache, rec['cache'])
        tag = args.mode+str(fit.c.old.FOLD[i])
        j = args.action
        x = {k: v[i:i+1] if k == 'h' else v[i:i+1, j:j+1] for k, v in x_all.items()}
        grid, = fit.cf.b.select(args.cache/'panel.npz', meta['panel'], ('ids',))
        ids = grid[i, j//3]
    path = args.model/(tag+'.pt')
    require(digest(path) == json.loads((args.model/'training.json').read_text())[tag]['weights'],
            'checkpoint pin')
    fit.train.validate(x)
    state = Review(fit.restore(path), fit.train.batch(x, np.array([0]), 'cpu'))
    row = dict(history=i, movement=x['moves'][0, 0].tolist(), checkpoint=tag, risk=state.risk(),
               alert=state.risk() >= .5, proposals=[])
    for step in range(2):
        result = state.request()
        if result is None:
            require(len(args.replies) <= step, 'reply after stop')
            break
        site, q = result
        addr = int(ids[site])
        loc = previous.location(addr) if args.panel == 'cf' else dict(tile=addr, frame=8)
        item = dict(index=site, source=loc, proof_given_danger=q)
        row['proposals'].append(item)
        if step >= len(args.replies):
            break
        reply = Reply[args.replies[step]]
        state.accept(site, reply)
        item.update(hypothetical_reply=reply.name, risk_after=None if state.proved else state.risk())
    row.update(physical_proof_reported=state.proved, decisions_issued=0)
    return row


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    panels = cli.add_subparsers(dest='panel', required=True)
    for name in ('cf', 'c5'):
        p = panels.add_parser(name)
        p.add_argument('--history', required=True, type=int)
        p.add_argument('--action', required=name == 'c5', type=int)
        p.add_argument('--model', required=True, type=Path)
        p.add_argument('--pin', required=True)
        p.add_argument('--mode', choices=fit.MODES, default='early')
        p.add_argument('--replies', choices=Reply.__members__, nargs='*', default=[])
        if name == 'cf':
            p.add_argument('--dxz', type=float, nargs=2)
            p.add_argument('--field', required=True, type=Path)
            p.add_argument('--bank', required=True, type=Path)
        else:
            p.add_argument('--cache', type=Path, required=True)
    args = cli.parse_args()
    require(len(args.replies) <= 2, 'two reads at most')
    print(json.dumps(one(args), allow_nan=False, indent=2))
