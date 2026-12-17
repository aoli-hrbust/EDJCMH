import torch
from torch import nn
from torch.nn import functional as F

from layers import MLP, HypergraphEncoder, PrototypeEvidence, RelationEvidence, prototype_score
from utils import balanced_axis_mean, beta_loss, diagnose, hash_pair_loss, binary_code


class PrototypeBank(nn.Module):
    def __init__(self, classes, dim, momentum=.95):
        super().__init__()
        if not 0 <= momentum < 1:
            raise ValueError('prototype momentum must be in [0,1)')
        self.momentum = momentum
        for name in ('image', 'text', 'image_negative', 'text_negative'):
            self.register_buffer(name, torch.zeros(classes, dim))
        self.register_buffer('counts', torch.zeros(classes))
        self.register_buffer('negative_counts', torch.zeros(classes))

    @torch.no_grad()
    def set_from_sums(self, sums_i, sums_t, counts, total_i, total_t, total_count):
        negative_counts = total_count - counts
        for bank, sums, n in ((self.image, sums_i, counts), (self.text, sums_t, counts),
                             (self.image_negative, total_i-sums_i, negative_counts),
                             (self.text_negative, total_t-sums_t, negative_counts)):
            bank.copy_(sums / n.clamp_min(1)[:, None])
        self.counts.copy_(counts)
        self.negative_counts.copy_(negative_counts)

    @torch.no_grad()
    def update(self, z_i, z_t, labels):
        for y, stored_counts, banks in ((labels, self.counts, (self.image, self.text)),
                                       (1-labels, self.negative_counts, (self.image_negative, self.text_negative))):
            counts = y.sum(0)
            present = counts > 0
            new = present & (stored_counts == 0)
            old = present & ~new
            for bank, z in zip(banks, (z_i, z_t)):
                center = y.T @ z.detach() / counts.clamp_min(1)[:, None]
                bank[new] = center[new]
                bank[old] = self.momentum * bank[old] + (1-self.momentum) * center[old]
            stored_counts.add_(counts)


class PCH(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.image_dim, self.text_dim = int(args.image_dim), int(args.text_dim)
        self.common_dim = int(getattr(args, 'common_dim', 128))
        self.nbit, self.classes = int(args.nbit), int(args.classes)
        if min(self.image_dim, self.text_dim, self.common_dim, self.nbit, self.classes) <= 0:
            raise ValueError('All feature, class and hash dimensions must be positive')
        drop = float(getattr(args, 'mlpdrop', .01))
        self.imageMLP = MLP([self.image_dim, self.common_dim], drop)
        self.textMLP = MLP([self.text_dim, self.common_dim], drop)
        self.fusion_layer = nn.Sequential(nn.Linear(2*self.common_dim, self.common_dim),
                                         nn.LayerNorm(self.common_dim), nn.GELU())
        self.hash_output = nn.Linear(self.common_dim, self.nbit)
        self.classify = nn.Linear(self.nbit, self.classes)
        self.prototypes = PrototypeBank(self.classes, self.common_dim, getattr(args, 'proto_momentum', .95))
        self.proto_tau = float(getattr(args, 'proto_tau', .2))
        self.category_i, self.category_t = (PrototypeEvidence(self.classes, self.proto_tau) for _ in range(2))
        k = int(getattr(args, 'hyper_k', 10))
        self.hypergraph_i, self.hypergraph_t = (HypergraphEncoder(self.common_dim, k) for _ in range(2))
        self.rel_tau = float(getattr(args, 'rel_tau', .2))
        self.rel_margin = float(getattr(args, 'rel_margin', .2))
        if self.rel_tau <= 0:
            raise ValueError('rel_tau must be positive')
        self.relation_i, self.relation_t = (RelationEvidence(self.rel_tau, self.rel_margin) for _ in range(2))
        self.pair_tau = float(getattr(args, 'pair_tau', .15))
        self.pair_margin = float(getattr(args, 'pair_margin', .2))
        self.pair_target = getattr(args, 'pair_target', 'margin')
        self.hash_correction = float(getattr(args, 'hash_correction', 1.0))
        self.conflict_weight = float(getattr(args, 'conflict_weight', 1.0))
        self.structure_weight = float(getattr(args, 'structure_weight', 1.0))
        self.transfer_weight = float(getattr(args, 'transfer_weight', 1.0))

    def encode(self, image, text):
        return F.normalize(self.imageMLP(image), dim=1), F.normalize(self.textMLP(text), dim=1)

    def hash_features(self, zi, zt):
        return torch.tanh(self.hash_output(self.fusion_layer(torch.cat((zi, zt), dim=1))))

    def forward(self, image, text, tgt=None):
        zi, zt = self.encode(image, text)
        code = self.hash_features(zi, zt)
        straight_through = code + (binary_code(code)-code).detach()
        return {'image': zi, 'text': zt, 'code': code, 'pred': self.classify(code),
                'pred_binary': self.classify(straight_through)}

    def auxiliary_losses(self, output, labels, kl_weight=0.0, correction=True, binary_mix=.5):
        if not self.training:
            raise RuntimeError('Evidence diagnostics are training-only; eval must call forward only')
        zi, zt = output['image'], output['text']
        pi, pt, ni, nt = [getattr(self.prototypes, key).detach().clone()
                          for key in ('image', 'text', 'image_negative', 'text_negative')]
        ci, ct = self.category_i(zi, pi, ni), self.category_t(zt, pt, nt)
        gi, gt = self.hypergraph_i(zi), self.hypergraph_t(zt)
        ri, rt = self.relation_i(zi, gi), self.relation_t(zt, gt)
        valid = ((self.prototypes.counts > 0) & (self.prototypes.negative_counts > 0)
                 & ((pi-ni).norm(dim=1) > 1e-6) & ((pt-nt).norm(dim=1) > 1e-6))
        weights = diagnose(ci['mean'], ct['mean'], ri['mean'], rt['mean'], labels, valid,
                           self.conflict_weight, self.structure_weight, self.transfer_weight)
        cls_mask, pair_mask, target = weights['class_mask'], weights['pair_mask'], weights['relation']
        ec = .5 * (balanced_axis_mean(beta_loss(ci['parameters'], labels, kl_weight), labels, cls_mask, dim=0)
                   + balanced_axis_mean(beta_loss(ct['parameters'], labels, kl_weight), labels, cls_mask, dim=0))
        er = .5 * (balanced_axis_mean(beta_loss(ri['parameters'], target, kl_weight), target, pair_mask)
                   + balanced_axis_mean(beta_loss(rt['parameters'], target, kl_weight), target, pair_mask))
        zero = output['code'].sum()*0
        p_i = p_t = r_i = r_t = p_h = r_h = zero
        if correction:
            p_i = balanced_axis_mean(F.binary_cross_entropy_with_logits(
                self.category_i.logits(zi, pi, ni, fixed_head=True), labels, reduction='none'),
                labels, cls_mask, weights['prompt_i'], dim=0)
            p_t = balanced_axis_mean(F.binary_cross_entropy_with_logits(
                self.category_t.logits(zt, pt, nt, fixed_head=True), labels, reduction='none'),
                labels, cls_mask, weights['prompt_t'], dim=0)
            r_i = balanced_axis_mean(F.binary_cross_entropy_with_logits(
                self.relation_i.logits(zi, gi, fixed_head=True), target, reduction='none'),
                target, pair_mask, weights['pair_i'])
            r_t = balanced_axis_mean(F.binary_cross_entropy_with_logits(
                self.relation_t.logits(zt, gt, fixed_head=True), target, reduction='none'),
                target, pair_mask, weights['pair_t'])
            if self.hash_correction > 0:
                with torch.no_grad():
                    ph = F.normalize(self.hash_features(pi, pt), dim=1)
                    nh = F.normalize(self.hash_features(ni, nt), dim=1)
                    hmask = cls_mask & ((ph-nh).norm(dim=1)[None, :] > 1e-6)
                hscore = prototype_score(F.normalize(output['code'], dim=1), ph, nh) / self.proto_tau
                p_h = balanced_axis_mean(F.binary_cross_entropy_with_logits(hscore, labels, reduction='none'),
                                        labels, hmask, .5*(weights['prompt_i']+weights['prompt_t']), dim=0)
                r_h = hash_pair_loss(output['code'], labels, self.pair_tau, self.pair_margin,
                                     binary_mix, .5*(weights['pair_i']+weights['pair_t']), self.pair_target)
        stats = {'proto_coverage': valid.float().mean().detach()}
        for kind, distributions, y, mask in (('class', (ci, ct), labels, cls_mask),
                                             ('rel', (ri, rt), target, pair_mask)):
            denom = mask.sum().clamp_min(1)
            stats[f'{kind}_error'] = sum((((d['mean'] >= .5) != (y > .5))*mask).sum()
                                         for d in distributions).detach() / (2*denom)
            stats[f'{kind}_uncertainty'] = sum((d['uncertainty']*mask).sum() for d in distributions).detach() / (2*denom)
            for tag, group, err in (('fnr', y > .5, lambda p: p < .5),
                                     ('fpr', y <= .5, lambda p: p >= .5)):
                group = group & mask
                stats[f'{kind}_{tag}'] = sum((err(d['mean'])*group).sum() for d in distributions).detach() / (2*group.sum().clamp_min(1))
        stats['class_conflict'] = weights['class_conflict'].sum() / cls_mask.sum().clamp_min(1)
        stats['rel_conflict'] = weights['relation_conflict'].sum() / pair_mask.sum().clamp_min(1)
        a = self.hash_correction
        return {'evidence_cls': ec, 'evidence_rel': er,
                'prompt': (.5*(p_i+p_t) + a*p_h)/(1+a),
                'relation': (.5*(r_i+r_t) + a*r_h)/(1+a),
                'prompt_i': p_i, 'prompt_t': p_t, 'relation_i': r_i, 'relation_t': r_t,
                'hash_prompt': p_h, 'hash_relation': r_h, 'weights': weights, 'stats': stats}

    @torch.no_grad()
    def update_prototypes(self, output, labels):
        self.prototypes.update(output['image'], output['text'], labels)
