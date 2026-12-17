import math

import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
      def __init__(self, hidden_dim, dropout=0.01):
        super().__init__()
        if len(hidden_dim) < 2 or any(d <= 0 for d in hidden_dim):
            raise ValueError('MLP requires positive input/output dimensions')
        blocks = []
        for din, dout in zip(hidden_dim[:-1], hidden_dim[1:]):
            blocks.extend([nn.Linear(din, dout), nn.LayerNorm(dout),
                           nn.GELU(), nn.Dropout(dropout)])
              blocks.append(nn.LayerNorm(hidden_dim[-1], elementwise_affine=False))
        self.layers = nn.Sequential(*blocks)

    def forward(self, x):
        return self.layers(x)


class HypergraphEncoder(nn.Module):
       def __init__(self, dim, k=10):
        super().__init__()
        if k < 1:
            raise ValueError('hyper_k must be >= 1')
        self.k = k
        self.edge_net = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
        self.node_net = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU())

    @torch.no_grad()
    def incidence(self, z):
        n = z.shape[0]
        similarity = z.detach() @ z.detach().T
        similarity.fill_diagonal_(-torch.inf)
        indices = similarity.topk(min(self.k, n - 1), dim=1).indices
        H = torch.eye(n, device=z.device, dtype=z.dtype)
        if indices.numel():
            centers = torch.arange(n, device=z.device)[:, None].expand_as(indices)
            H[indices.reshape(-1), centers.reshape(-1)] = 1
        return H

    def forward(self, z, return_incidence=False):
        H = self.incidence(z)
        edge = self.edge_net((H.T @ z) / H.sum(0).clamp_min(1)[:, None])
        context = (H @ edge) / H.sum(1).clamp_min(1)[:, None]
        g = F.normalize(z + self.node_net(torch.cat((z, context), dim=-1)), dim=-1)
        return (g, H) if return_incidence else g


def evidence_distribution(evidence):
    parameters = evidence.float() + 1.0
    strength = parameters.sum(-1)
    return {'parameters': parameters, 'mean': parameters[..., 0] / strength,
            'uncertainty': 2.0 / strength}


class PrototypeEvidence(nn.Module):
     def __init__(self, classes, temperature=0.2):
        super().__init__()
        if temperature <= 0:
            raise ValueError('prototype temperature must be positive')
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))
        self.bias = nn.Parameter(torch.zeros(classes))
        self.strength_net = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))

    def logits(self, z, prototypes, negative, fixed_head=False):
        scale = self.log_scale.exp().clamp(0.1, 100.0)
        bias = self.bias
        if fixed_head:
            scale, bias = scale.detach(), bias.detach()
        return scale * prototype_score(z, prototypes, negative) - bias

    def forward(self, z, prototypes, negative):
        similarity = prototype_score(z, prototypes, negative)
        logits = self.logits(z, prototypes, negative)
        descriptors = torch.stack((similarity, logits.abs()), dim=-1)
        strength = F.softplus(self.strength_net(descriptors).squeeze(-1)) + 1e-4
        p = torch.sigmoid(logits)
        evidence = torch.stack((strength * p, strength * (1 - p)), dim=-1)
        output = evidence_distribution(evidence)
        output['logits'] = logits
        return output


def prototype_score(z, positive, negative):
    positive, negative = positive.detach(), negative.detach()
    direction = F.normalize(positive - negative, dim=-1)
    midpoint = 0.5 * (positive + negative)
    return z @ direction.T - (midpoint * direction).sum(-1)


class RelationEvidence(nn.Module):

    def __init__(self, temperature=.2, margin=.2):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / temperature)))
        self.mix = nn.Parameter(torch.zeros(2))
        self.bias = nn.Parameter(torch.tensor(margin / temperature))
        self.strength_net = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))

    def logits(self, z, g, fixed_head=False):
        scale, mix, bias = self.log_scale.exp().clamp(.1, 100), self.mix.softmax(0), self.bias
        if fixed_head:
            scale, mix, bias = scale.detach(), mix.detach(), bias.detach()
        return scale * (mix[0] * (z @ z.T) + mix[1] * (g @ g.T)) - bias

    def forward(self, z, g):
        logits = self.logits(z, g)
        strength = F.softplus(self.strength_net(torch.stack((z @ z.T, g @ g.T), -1)).squeeze(-1)) + 1e-4
        p = logits.sigmoid()
        result = evidence_distribution(torch.stack((strength * p, strength * (1-p)), -1))
        result['logits'] = logits
        return result
