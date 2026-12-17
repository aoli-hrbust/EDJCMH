import argparse
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data import load_data, my_dataset, dataset_tuple, validate_data, training_label_summary
from model import PCH
from utils import *


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 'yes', '1'):
        return True
    if value.lower() in ('false', 'no', '0'):
        return False
    raise argparse.ArgumentTypeError('expected true/false')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=('flickr', 'nuswide', 'coco'), default='flickr')
    p.add_argument('--data_root', default=None)
    p.add_argument('--data_path', default=None)
    p.add_argument('--nbit', type=int, default=128)
    p.add_argument('--common_dim', type=int, default=128)
    p.add_argument('--epochs', type=int, default=140)
    p.add_argument('--schedule_epochs', type=int, default=None, help='plan')
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--mlpdrop', type=float, default=0.01)
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--eval_batch_size', type=int, default=512)
    p.add_argument('--seed', type=int, default=2025)
    p.add_argument('--device', default='auto', help='auto/cpu/cuda/cuda:0')
    p.add_argument('--warmup_epochs', type=int, default=5)
    p.add_argument('--evidence_warmup_epochs', type=int, default=5)
    p.add_argument('--ramp_epochs', type=int, default=10)
    p.add_argument('--hyper_k', type=int, default=10)
    p.add_argument('--proto_momentum', type=float, default=0.95)
    p.add_argument('--proto_tau', type=float, default=0.2)
    p.add_argument('--rel_tau', type=float, default=0.2)
    p.add_argument('--rel_margin', type=float, default=0.2)
    p.add_argument('--pair_tau', type=float, default=0.15)
    p.add_argument('--pair_margin', type=float, default=0.2)
    p.add_argument('--pair_target', choices=('margin','graded','binary'), default='margin')
    p.add_argument('--binary_mix', type=float, default=0.5)
    p.add_argument('--binary_ramp_epochs', type=int, default=20)
    p.add_argument('--hash_correction', type=float, default=1.0)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--min_lr_ratio', type=float, default=0.1)
    p.add_argument('--val_fraction', type=float, default=0.0)
    p.add_argument('--val_every', type=int, default=5)
    p.add_argument('--val_max_queries', type=int, default=1024)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--conflict_weight', type=float, default=1.0)
    p.add_argument('--structure_weight', type=float, default=1.0)
    p.add_argument('--transfer_weight', type=float, default=1.0)
    p.add_argument('--param_clf', type=float, default=1.0)
    p.add_argument('--param_sim', type=float, default=1.0)
    p.add_argument('--param_quant', type=float, default=1.0)
    p.add_argument('--param_evidence', type=float, default=0.1)
    p.add_argument('--param_prompt', type=float, default=0.1)
    p.add_argument('--param_relation', type=float, default=0.1)
    p.add_argument('--kl_weight', type=float, default=0.001)
    p.add_argument('--grad_clip', type=float, default=5.0)
    p.add_argument('--log_every', type=int, default=1)
    p.add_argument('--log_dir', default='./logs_v2')
    p.add_argument('--checkpoint_dir', default='./checkpoints_v2')
    p.add_argument('--save_flag', nargs='?', const=True, default=True, type=str2bool)
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--eval_only', action='store_true')
    p.add_argument('--skip_final_eval', action='store_true')
    p.add_argument('--report_soft_map', action='store_true')
    p.add_argument('--self_test', action='store_true')
    return p


def configure(args, dset):
    validate_data(dset)
    args.image_dim, args.text_dim, args.classes = (dset.I_tr.shape[1], dset.T_tr.shape[1], dset.L_tr.shape[1])
    for key in ('epochs', 'batch_size', 'eval_batch_size', 'common_dim', 'nbit', 'log_every', 'val_every', 'val_max_queries'):
        if getattr(args, key) < 1:
            raise ValueError(f'{key} must be >= 1')
    for key in ('warmup_epochs', 'evidence_warmup_epochs', 'ramp_epochs', 'param_clf',
                'param_sim', 'param_quant', 'param_evidence', 'param_prompt',
                'param_relation', 'kl_weight', 'conflict_weight', 'structure_weight', 'transfer_weight',
                'hash_correction', 'weight_decay', 'patience', 'binary_ramp_epochs'):
        if getattr(args, key) < 0:
            raise ValueError(f'{key} must be nonnegative')
    if args.lr <= 0 or args.grad_clip <= 0 or not 0 <= args.mlpdrop < 1:
        raise ValueError('Invalid lr/grad_clip/mlpdrop')
    if args.schedule_epochs is not None and args.schedule_epochs < 1:
        raise ValueError('schedule_epochs must be positive')
    if args.eval_only and args.skip_final_eval:
        raise ValueError('eval_only and skip_final_eval are mutually exclusive')
    if not (0 <= args.binary_mix <= 1 and 0 <= args.val_fraction < .5 and 0 < args.min_lr_ratio <= 1):
        raise ValueError('Invalid binary_mix/val_fraction/min_lr_ratio')
    if min(args.pair_tau, args.proto_tau, args.rel_tau) <= 0 or not (-1 < args.pair_margin < 1 and -1 < args.rel_margin < 1):
        raise ValueError('Invalid temperature/margin')
    if args.pair_target == 'margin' and args.pair_margin <= 0:
        raise ValueError('margin target requires a positive separation margin')
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu')
    return args


def make_loader(dset, split, batch_size, shuffle, device, indices=None):
    dataset = my_dataset(*(getattr(dset, f'{key}_{split}') for key in ('I', 'T', 'L')))
    if indices is not None:
        dataset = Subset(dataset, np.asarray(indices).tolist())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=False, num_workers=0, pin_memory=str(device).startswith('cuda'))


@torch.no_grad()
def initialize_prototypes(model, loader, device):
    was_training = model.training
    model.eval()
    sum_i = torch.zeros_like(model.prototypes.image)
    sum_t = torch.zeros_like(model.prototypes.text)
    counts = torch.zeros_like(model.prototypes.counts)
    total_i, total_t, total_count = torch.zeros_like(sum_i[0]), torch.zeros_like(sum_t[0]), 0
    for _, image, text, labels in loader:
        image, text, labels = (x.to(device, non_blocking=True) for x in (image, text, labels))
        zi, zt = model.encode(image, text)
        sum_i.add_(labels.T @ zi)
        sum_t.add_(labels.T @ zt)
        counts.add_(labels.sum(0))
        total_i.add_(zi.sum(0))
        total_t.add_(zt.sum(0))
        total_count += len(labels)
    model.prototypes.set_from_sums(sum_i, sum_t, counts, total_i, total_t, total_count)
    model.train(was_training)



def training_partition(labels, fraction, seed):
    n = len(labels)
    if fraction == 0:
        return np.arange(n), np.empty(0, dtype=np.int64)
    if n < 4:
        raise ValueError('Internal validation requires at least four training samples')
    order = np.random.default_rng(seed).permutation(n)
    count = min(n-2, max(1, int(n*fraction)))
    val, fit = list(order[:count]), list(order[count:])
    for c in range(labels.shape[1]):
        for value in (0, 1):
            if not np.any(labels[fit, c] == value):
                match = next((i for i in val if labels[i,c] == value), None)
                if match is not None:
                    val.remove(match)
                    fit.append(match)
    if not val:
        raise ValueError('No internal validation samples remain after preserving class coverage')
    return np.asarray(fit), np.asarray(val)


@torch.no_grad()
def validate_training(model, dset, train_indices, validation_indices, args):
    was_training = model.training
    model.eval()
    def collect(indices):
        result = []
        for _, image, text, _ in make_loader(dset, 'tr', args.eval_batch_size, False, args.device, indices):
            result.append(model(image.to(args.device), text.to(args.device))['code'].cpu())
        return torch.cat(result)
    retrieval = collect(train_indices)
    queries = validation_indices[:args.val_max_queries]
    q = collect(queries)
    score = calculate_map(binary_code(q.numpy()), binary_code(retrieval.numpy()),
                          dset.L_tr[queries], dset.L_tr[train_indices])
    soft = calculate_map(q.numpy(), retrieval.numpy(), dset.L_tr[queries], dset.L_tr[train_indices])
    metrics = {f'val_{k}': float(v) for k, v in code_diagnostics(retrieval).items()}
    metrics.update(val_map=score, val_soft_map=soft)
    model.train(was_training)
    return metrics


def train(args, dset):
    args = configure(args, dset)
    device = torch.device(args.device)
    log = logger(f'{args.dataset}_{args.nbit}', args.log_dir)
    log.info('Training Stage...')
    log.info('Config: %s', json.dumps(vars(args), ensure_ascii=False, sort_keys=True))
    model = PCH(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fit, validation = training_partition(dset.L_tr, args.val_fraction, args.seed)
    loader = make_loader(dset, 'tr', args.batch_size, True, device, fit)
    reference_loader = make_loader(dset, 'tr', args.eval_batch_size, False, device, fit)
    log.info('FIT=%d, internal VAL=%d; query/db are not used for training or selection.', len(fit), len(validation))
    log.info('FIT label statistics: %s', json.dumps(training_label_summary(dset.L_tr[fit], args.seed), sort_keys=True))
    use_aux = any(x > 0 for x in (args.param_evidence, args.param_prompt, args.param_relation))
    correction_start = args.warmup_epochs + args.evidence_warmup_epochs
    if use_aux and args.epochs <= correction_start:
        log.warning('Current epochs do not reach joint correction; increase --epochs to test the full method.')
    start = time.perf_counter()
    history, best_state, best_optimizer = [], None, None
    best_score, best_epoch, stale = -1., 0, 0
    for epoch in range(args.epochs):
        model.train()
        progress = min(1., epoch/max(1,(args.schedule_epochs or args.epochs)-1))
        lr_ratio = args.min_lr_ratio + (1-args.min_lr_ratio)*.5*(1+math.cos(math.pi*progress))
        for group in optimizer.param_groups:
            group['lr'] = args.lr * lr_ratio
        evidence_on = use_aux and epoch >= args.warmup_epochs
        if use_aux and epoch == args.warmup_epochs:
            initialize_prototypes(model, reference_loader, device)
            log.info('Initialized prototypes from FIT split only.')
        correction_on = evidence_on and epoch >= correction_start
        ramp = min(1., (epoch-correction_start+1)/max(1,args.ramp_epochs)) if correction_on else 0.
        quant_ramp = min(1., max(0., (epoch-args.warmup_epochs+1)/max(1,args.binary_ramp_epochs)))
        binary_mix = args.binary_mix * quant_ramp
        kl_ramp = min(1., (epoch-args.warmup_epochs+1)/max(1,args.evidence_warmup_epochs))
        totals, seen = {}, 0
        for _, image, text, labels in loader:
            image, text, labels = (x.to(device, non_blocking=True) for x in (image, text, labels))
            optimizer.zero_grad(set_to_none=True)
            output = model(image, text)
            basic = hash_losses(output['code'], output['pred'], labels, args.pair_tau, args.pair_margin, binary_mix,
                                binary_prediction=output['pred_binary'], pair_target=args.pair_target)
            zero = output['code'].sum()*0
            auxiliary = {k: zero for k in ('evidence_cls','evidence_rel','prompt','relation','hash_prompt','hash_relation')}
            auxiliary['stats'] = {}
            if evidence_on:
                auxiliary = model.auxiliary_losses(output, labels, args.kl_weight*kl_ramp, correction_on, binary_mix)
            main_loss = args.param_clf*basic['clf'] + args.param_sim*basic['sim'] + args.param_quant*quant_ramp*basic['quant']
            aux_loss = (args.param_evidence*(auxiliary['evidence_cls']+auxiliary['evidence_rel'])
                        + ramp*(args.param_prompt*auxiliary['prompt']+args.param_relation*auxiliary['relation']))
            loss = main_loss + aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch+1}')
            loss.backward()
            group_norms = {}
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    key = name.split('.')[0]
                    group_norms[key] = group_norms.get(key, zero.detach()) + parameter.grad.detach().square().sum()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            if evidence_on:
                model.update_prototypes(output, labels)
            metrics = {**basic, **{k: auxiliary[k] for k in ('evidence_cls','evidence_rel','prompt','relation','hash_prompt','hash_relation')},
                       **auxiliary['stats'], **{f'grad_{k}': v.sqrt() for k,v in group_norms.items()},
                       'loss': loss, 'main_loss': main_loss, 'aux_loss': aux_loss, 'grad_norm': grad_norm,
                       'quant_gap': (1-output['code'].abs()).mean()}
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.) + float(value.detach())*len(labels)
            seen += len(labels)
        record = {key: value/seen for key,value in totals.items()}
        record.update(epoch=epoch+1, correction_ramp=ramp, quant_ramp=quant_ramp,
                      binary_mix=binary_mix, lr=optimizer.param_groups[0]['lr'])
        if (epoch+1) % args.log_every == 0 or epoch+1 == args.epochs:
            log.info('Epoch [%3d/%3d], Loss: %.6f, Clf: %.6f, Sim: %.6f, Quant: %.6f, '
                     'Evi-C: %.6f, Evi-R: %.6f, Prompt: %.6f, Rel-Corr: %.6f, ramp: %.3f, STE: %.3f, lr: %.7f',
                     epoch+1,args.epochs,record['loss'],record['clf'],record['sim'],record['quant'],
                     record['evidence_cls'],record['evidence_rel'],record['prompt'],record['relation'],ramp,binary_mix,record['lr'])
            if evidence_on:
                log.info('Diagnosis: class_error=%.4f, class_FNR=%.4f, class_FPR=%.4f, '
                         'rel_FNR=%.4f, rel_FPR=%.4f, coverage=%.4f, grad_hash=%.4f, grad_fusion=%.4f',
                         record['class_error'],record['class_fnr'],record['class_fpr'],record['rel_fnr'],
                         record['rel_fpr'],record['proto_coverage'],record.get('grad_hash_output',0),record.get('grad_fusion_layer',0))
        should_validate = len(validation) and ((epoch+1)%args.val_every == 0 or epoch+1 == args.epochs)
        if should_validate:
            record.update(validate_training(model, dset, fit, validation, args))
            log.info('TRAIN-holdout MAP=%.5f, soft_MAP=%.5f, quant_gap=%.4f, entropy=%.4f, dead_bits=%.4f, corr=%.4f',
                     record['val_map'],record['val_soft_map'],record['val_quant_gap'],record['val_bit_entropy'],record['val_dead_bits'],record['val_bit_correlation'])
            if record['val_map'] > best_score + 1e-8:
                best_score, best_epoch, stale = record['val_map'], epoch+1, 0
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                best_optimizer = copy.deepcopy(optimizer.state_dict())
            else:
                stale += 1
        history.append(record)
        ready = epoch+1 >= max(correction_start+args.ramp_epochs, args.warmup_epochs+args.binary_ramp_epochs)
        if should_validate and args.patience and stale >= args.patience and ready:
            log.info('Internal-validation early stop at epoch %d.', epoch+1)
            break
    selected_epoch = epoch+1
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        optimizer.load_state_dict(best_optimizer)
        selected_epoch = best_epoch
        log.info('Selected epoch=%d by TRAIN-holdout binary MAP=%.5f.', best_epoch, best_score)
        if use_aux and best_epoch <= correction_start:
            log.warning('Selected checkpoint predates correction: report this phase honestly; correction did not win validation.')
    else:
        log.info('No internal validation: returning final epoch; training loss is not a selection metric.')
    log.info('Training Time: %.4f', time.perf_counter()-start)
    history_path = Path(args.log_dir) / f'{args.dataset}_{args.nbit}_seed{args.seed}_history.json'
    history_path.write_text(json.dumps(history,indent=2),encoding='utf-8')
    if args.save_flag:
        folder = Path(args.checkpoint_dir)
        folder.mkdir(parents=True,exist_ok=True)
        path = folder / f'{args.dataset}_{args.nbit}_seed{args.seed}.pt'
        temporary = path.with_suffix('.pt.tmp')
        torch.save({'method':'dual_semantic_evidence_v2','args':vars(args),'epoch':selected_epoch,
                    'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),
                    'fit_indices':fit.tolist(),'validation_indices':validation.tolist(),
                    'best_validation_map':best_score if best_state is not None else None}, temporary)
        os.replace(temporary,path)
        log.info('Model saved to: %s',path)
    return model


@torch.no_grad()
def encode_split(model, dset, split, args, continuous=False):
    device = next(model.parameters()).device
    loader = make_loader(dset, split, args.eval_batch_size, False, device)
    codes = []
    for _, image, text, _labels in loader:
        result = model(image.to(device, non_blocking=True), text.to(device, non_blocking=True))
        codes.append(result['code'].cpu().numpy())
    codes = np.concatenate(codes, axis=0)
    return codes if continuous else binary_code(codes)


def eval(model, dset, args):
    was_training = model.training
    model.eval()
    log = logger(f'{args.dataset}_{model.nbit}', args.log_dir)
    start = time.perf_counter()
    retrieval_soft = encode_split(model, dset, 'db', args, continuous=True)
    retrieval_code = binary_code(retrieval_soft)
    retrieval_time = time.perf_counter() - start
    start = time.perf_counter()
    query_soft = encode_split(model, dset, 'te', args, continuous=True)
    query_code = binary_code(query_soft)
    query_time = time.perf_counter() - start
    result = calculate_map(query_code, retrieval_code, dset.L_te, dset.L_db)
    ndcg = calculate_ndcg(query_code, retrieval_code, dset.L_te, dset.L_db, k=1000)
    metrics_map = calculate_top_map(qu_B=query_code.astype(np.int8),
                                    re_B=retrieval_code.astype(np.int8),
                                    qu_L=dset.L_te,
                                    re_L=dset.L_db,
                                    topk=50)

    #metrics_map = 0
    metrics_ndcg = calculate_ndcg(query_code, retrieval_code, dset.L_te, dset.L_db, 100)
    metrics_recall = Recall_at_K(query_code, retrieval_code, dset.L_te, dset.L_db)
    log.info('[mAP@K] %s,[NDCG@K] %s,[Recall@K] %s' % (metrics_map, metrics_ndcg, metrics_recall))
    log.info('Query size: %d', len(dset.I_te))
    log.info('[Retrieval time] %.4f, [Query time] %.4f', retrieval_time, query_time)
    log.info('[NDCG] %.4f', ndcg)
    log.info('[MAP] %.4f', result)
    diagnostics = {k: float(v) for k,v in code_diagnostics(torch.from_numpy(retrieval_soft)).items()}
    log.info('Retrieval-code diagnostics: %s', json.dumps(diagnostics, sort_keys=True))
    if args.report_soft_map:
        soft_map = calculate_map(query_soft, retrieval_soft, dset.L_te, dset.L_db)
        log.info('[Continuous inner-product MAP, diagnostic only] %.4f; soft-minus-binary=%.4f', soft_map, soft_map-result)
    model.train(was_training)
    return result


def load_model(checkpoint, dset, device):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload.get('method') != 'dual_semantic_evidence_v2':
        raise ValueError('Checkpoint is not from this method/version')
    saved = argparse.Namespace(**payload['args'])
    expected = (dset.I_tr.shape[1], dset.T_tr.shape[1], dset.L_tr.shape[1])
    if (saved.image_dim, saved.text_dim, saved.classes) != expected:
        raise ValueError('Checkpoint/data dimensions disagree')
    model = PCH(saved).to(device)
    model.load_state_dict(payload['model_state'], strict=True)
    return model


def run_self_tests():
    seed_setting(7)
    torch.set_num_threads(1)
    args = build_parser().parse_args([])
    args.image_dim, args.text_dim, args.classes = 9, 11, 3
    args.common_dim, args.nbit, args.mlpdrop, args.device = 12, 16, 0.0, 'cpu'
    labels = torch.tensor([[1,0,0], [1,1,0], [0,1,0], [0,0,1],
                           [1,0,1], [0,1,1], [1,1,1], [0,0,0]], dtype=torch.float32)
    image, text = torch.randn(8, 9), torch.randn(8, 11)
    model = PCH(args).train()
    with torch.no_grad():
        model.update_prototypes(model(image, text), labels)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    output = model(image, text)
    aux = model.auxiliary_losses(output, labels, kl_weight=.01, correction=True)
    basic = hash_losses(output['code'], output['pred'], labels, binary_prediction=output['pred_binary'])
    assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items()), 'forward mutated state'
    assert not any(v.requires_grad for v in aux['weights'].values()), 'diagnosis gradient leaked'

    def gradient_groups(loss):
        entries = list(model.named_parameters())
        gradients = torch.autograd.grad(loss, [p for _, p in entries], allow_unused=True, retain_graph=True)
        return {name.split('.')[0] for (name, _), g in zip(entries, gradients)
                if g is not None and g.abs().sum().item() > 1e-10}

    enc = {'imageMLP', 'textMLP'}
    assert gradient_groups(aux['evidence_cls']) == enc | {'category_i', 'category_t'}
    assert gradient_groups(aux['evidence_rel']) == enc | {'hypergraph_i', 'hypergraph_t', 'relation_i', 'relation_t'}
    assert gradient_groups(aux['prompt_i']) == {'imageMLP'}, 'prompt must not update donor/head/hash'
    assert gradient_groups(aux['prompt_t']) == {'textMLP'}
    assert gradient_groups(aux['relation_i']) == {'imageMLP', 'hypergraph_i'}
    assert gradient_groups(aux['relation_t']) == {'textMLP', 'hypergraph_t'}
    assert gradient_groups(aux['hash_prompt']) == enc | {'fusion_layer', 'hash_output'}
    assert gradient_groups(aux['hash_relation']) == enc | {'fusion_layer', 'hash_output'}
    assert gradient_groups(sum(basic.values())) == enc | {'fusion_layer', 'hash_output', 'classify'}
    total = sum(basic.values()) + sum(aux[k] for k in ('evidence_cls', 'evidence_rel', 'prompt', 'relation'))
    total.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), f'dead/nonfinite parameter: {name}'
    torch.optim.Adam(model.parameters(), lr=.001).step()
    model.update_prototypes(output, labels)
    print('PASS: exact loss-to-module gradient routes, detached weights, finite backward/EMA')

    h = torch.tensor([[.9, .6, -.7, -.8], [.7, .8, -.6, -.9], [-.8,-.9,.7,.6]], requires_grad=True)
    y = torch.tensor([[1.,0.],[1.,0.],[0.,1.]])
    assert not torch.isclose(hash_pair_loss(h, y, binary_mix=0), hash_pair_loss(.01*h, y, binary_mix=0))
    b = binary_code(h)
    dist = .5*(4-b@b.T)
    torch.testing.assert_close(b@b.T/4, 1-2*dist/4)
    wrong_relations = torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
    assert torch.autograd.grad(hash_pair_loss(h,wrong_relations,binary_mix=1),h)[0].abs().sum() > 0
    optimum = torch.full((2,1), math.sqrt(math.tanh(.5)), requires_grad=True)
    graded = hash_pair_loss(optimum, torch.ones(2,1), binary_mix=0, pair_target='graded')
    assert abs(float(graded.detach())) < 1e-6
    assert torch.autograd.grad(graded,optimum)[0].abs().max() < 1e-6
    assert torch.isfinite(hash_pair_loss(h,y,temperature=.01))
    feasible = torch.tensor([[1.,1.,1.,1.],[1.,1.,1.,-1.],[-1.,-1.,-1.,-1.]], requires_grad=True)
    interval_loss = hash_pair_loss(feasible, y, binary_mix=1)
    assert interval_loss == 0 and torch.autograd.grad(interval_loss,feasible)[0].eq(0).all()
    logits = torch.full((2,3), 12., requires_grad=True)
    wrong = hash_losses(torch.randn(2,4).tanh(), logits, torch.zeros(2,3))['clf']
    assert torch.autograd.grad(wrong,logits)[0].abs().sum() > .9
    from layers import prototype_score
    pos, neg = torch.tensor([[2., 1.]]), torch.tensor([[0., 1.]])
    samples = torch.tensor([[2.,1.],[0.,1.]])
    expected = torch.tensor([[1.],[-1.]])
    torch.testing.assert_close(prototype_score(samples,pos,neg), expected)
    shift = torch.tensor([[10.,-4.]])
    torch.testing.assert_close(prototype_score(samples+shift,pos+shift,neg+shift), expected)
    print('PASS: Hamming objective, nonzero STE gradients, BCE saturation regression, prototype common-component cancellation')

    probe = PCH(args).train()
    probe.load_state_dict(initial)
    before = probe(image, text)
    extra = probe.auxiliary_losses(before, labels, .01)
    hash_weights = probe.hash_output.weight.detach().clone()
    encoder_optimizer = torch.optim.SGD(list(probe.imageMLP.parameters()) + list(probe.textMLP.parameters()), lr=.01)
    encoder_optimizer.zero_grad()
    sum(extra[k] for k in ('evidence_cls', 'evidence_rel', 'prompt', 'relation')).backward()
    encoder_optimizer.step()
    with torch.no_grad():
        assert not torch.allclose(before['code'], probe(image, text)['code'], atol=1e-7, rtol=1e-7)
        assert torch.equal(hash_weights, probe.hash_output.weight)
    z = torch.nn.functional.normalize(torch.randn(8, args.common_dim), dim=1).requires_grad_()
    graph = probe.hypergraph_i
    graph.k = 2
    context, incidence = graph(z, return_incidence=True)
    assert not incidence.requires_grad and incidence.sum(0).eq(3).all()
    direction = torch.arange(1, args.common_dim + 1, dtype=z.dtype)
    neighbor_gradient = torch.autograd.grad((context[0] * direction).sum(), z)[0]
    assert neighbor_gradient[1:].abs().sum() > 1e-6
    print('PASS: auxiliary-only encoder update changes hash outputs; hyperedge neighbor gradients exist')

    model.eval()
    with torch.no_grad():
        base = model(image, text)['code']
        wrong_labels = model(image, text, 1 - labels)['code']
        singles = torch.cat([model(image[i:i+1], text[i:i+1])['code'] for i in range(8)])
        assert torch.equal(base, wrong_labels), 'label leakage'
        torch.testing.assert_close(base, singles, atol=1e-6, rtol=1e-5)
        assert torch.equal(binary_code(base), binary_code(singles)), 'batch-dependent hash code'
        perm = torch.tensor([4, 0, 7, 2, 6, 1, 5, 3])
        torch.testing.assert_close(model(image[perm], text[perm])['code'], base[perm])
        model.prototypes.image.normal_()
        model.prototypes.text.normal_()
        for name, parameter in model.named_parameters():
            if name.startswith(('category_', 'relation_', 'hypergraph_')):
                parameter.add_(torch.randn_like(parameter))
        assert torch.equal(base, model(image, text)['code']), 'auxiliary state affected inference'
    print('PASS: label-free, batch-independent inference and no prototype/graph dependency')

    y = torch.ones(2, 1)
    good = torch.full_like(y, .9)
    bad = torch.full_like(y, .1)
    rel = torch.ones(2, 2) * .9
    w = diagnose(bad, bad, rel, rel, y, torch.ones(1, dtype=torch.bool))
    assert w['class_conflict'].eq(0).all() and w['prompt_i'].gt(0).all()
    w = diagnose(good, bad, rel, rel, y, torch.ones(1, dtype=torch.bool))
    assert (w['prompt_t'] > w['class_t']).all()
    assert torch.equal(w['prompt_i'], w['class_i']) and w['pair_i'].diag().eq(0).all()
    print('PASS: common errors retained, transfer direction and diagonal exclusion')

    yy = labels[:6]
    probs = torch.rand_like(yy)
    pair = torch.rand(6, 6)
    pair = (pair + pair.T) / 2
    weights = diagnose(probs, probs, pair, pair, yy, torch.ones(3, dtype=torch.bool))
    reference = torch.zeros_like(yy)
    for i in range(6):
        pos_ids = [j for j in range(6) if j != i and (yy[i] * yy[j]).sum() > 0]
        neg_ids = [j for j in range(6) if j != i and (yy[i] * yy[j]).sum() == 0]
        for c in range(3):
            positive = sum(yy[i,c] * yy[j,c] / (yy[i]*yy[j]).sum() * (1-pair[i,j]) for j in pos_ids)
            negative = sum(probs[i,c] * probs[j,c] / (probs[i]*probs[j]).sum().clamp_min(1e-8) * pair[i,j] for j in neg_ids)
            reference[i,c] = .5 * (positive / max(1,len(pos_ids)) + negative / max(1,len(neg_ids)))
    torch.testing.assert_close(weights['rho_i'], reference)
    print('PASS: vectorized category-relation attribution matches independent definition')

    parameters = torch.rand(5, 2) * 4 + 1
    y = torch.tensor([0., 1., 1., 0., 1.])
    aa = y + (1-y) * parameters[:, 0]
    bb = 1-y + y * parameters[:, 1]
    kl = torch.distributions.kl_divergence(torch.distributions.Beta(aa, bb),
                                          torch.distributions.Beta(torch.ones(5), torch.ones(5)))
    torch.testing.assert_close(beta_loss(parameters, y, 1) - beta_loss(parameters, y, 0), kl)
    assert torch.allclose(beta_loss(torch.ones(5, 2), y), torch.ones(5))

    for bits in (16, 64, 128):
        local = copy.copy(args)
        local.nbit = bits
        single = PCH(local).train()
        for target in (torch.zeros(1, 3), torch.ones(1, 3)):
            single.zero_grad(set_to_none=True)
            out = single(image[:1], text[:1])
            single.update_prototypes(out, target)
            out = single(image[:1], text[:1])
            extra = single.auxiliary_losses(out, target, .01)
            loss = sum(hash_losses(out['code'], out['pred'], target).values())
            loss = loss + sum(extra[k] for k in ('evidence_cls', 'evidence_rel', 'prompt', 'relation'))
            assert torch.isfinite(loss)
            loss.backward()
            assert out['code'].shape == (1, bits)
    print('PASS: Beta loss, singleton batches, absent classes, 16/64/128-bit backward')

    one = np.ones((2, 128), dtype=np.int8)
    one[1] = -1
    np.testing.assert_array_equal(calculate_hamming(one[0], one), [0, 128])
    assert calculate_map(one[:1], one, np.array([[1, 0]]), np.eye(2)) == 1
    assert calculate_ndcg(one[:1], one, np.array([[1, 0]]), np.eye(2), 100) == 1
    codes = np.array([[1,1,1,1], [-1,1,1,1], [-1,-1,1,1]], dtype=np.int8)
    relevance = np.array([[1], [0], [1]])
    assert np.isclose(calculate_map(codes[:1], codes, np.ones((1,1)), relevance), (1 + 2/3)/2)
    assert set(binary_code(np.array([0., -1., 1.])).tolist()) == {-1, 1}
    print('PASS: exact Hamming distance (including 128-bit), MAP, small-database NDCG')

    with tempfile.TemporaryDirectory(prefix='semantic-evidence-check-') as folder:
        import h5py
        arrays = {}
        for suffix, sl in (('tr', slice(None)), ('db', slice(None)), ('te', slice(0, 3))):
            arrays.update({f'I_{suffix}': image[sl].numpy(), f'T_{suffix}': text[sl].numpy(),
                           f'L_{suffix}': labels[sl].numpy()})
        mat = Path(folder) / 'fixture.mat'
        with h5py.File(mat, 'w') as handle:
            for name, value in arrays.items():
                handle.create_dataset(name, data=value.T)
        dset = load_data('flickr', data_path=mat)
        for name, value in arrays.items():
            np.testing.assert_array_equal(getattr(dset, name), value)
        local = copy.copy(args)
        local.epochs, local.warmup_epochs, local.evidence_warmup_epochs, local.ramp_epochs = 3, 1, 1, 1
        local.batch_size, local.eval_batch_size = 7, 3
        local.log_dir, local.checkpoint_dir = folder + '/logs', folder + '/checkpoints'
        trained = train(local, dset)
        score = eval(trained, dset, local)
        assert np.isfinite(score) and 0 <= score <= 1
        checkpoint = Path(local.checkpoint_dir) / f'flickr_{local.nbit}_seed{local.seed}.pt'
        restored = load_model(checkpoint, dset, 'cpu').eval()
        trained.eval()
        with torch.no_grad():
            torch.testing.assert_close(trained(image, text)['code'], restored(image, text)['code'])
        history = json.loads((Path(local.log_dir) / f'flickr_{local.nbit}_seed{local.seed}_history.json').read_text())
        assert history[0]['evidence_cls'] == 0 and history[0]['prompt'] == 0
        assert history[1]['evidence_cls'] > 0 and history[1]['prompt'] == 0
        assert history[2]['prompt'] > 0 and history[2]['correction_ramp'] == 1
        log = logger(f'flickr_{local.nbit}', local.log_dir)
        for handler in list(log.handlers):
            handler.close()
            log.removeHandler(handler)
        local.val_fraction, local.val_every, local.epochs, local.binary_ramp_epochs = .25, 1, 4, 1
        fit, val = training_partition(dset.L_tr, local.val_fraction, local.seed)
        assert not set(fit) & set(val) and set(fit) | set(val) == set(range(len(labels)))
        selected = train(local, dset)
        values = validate_training(selected, dset, fit, val, local)
        poisoned = dset._replace(L_db=1-dset.L_db, L_te=1-dset.L_te,
                                 I_db=dset.I_db*100, T_te=dset.T_te*100)
        assert values == validate_training(selected, poisoned, fit, val, local), 'query/db leaked into selection'
        history = json.loads((Path(local.log_dir) / f'flickr_{local.nbit}_seed{local.seed}_history.json').read_text())
        payload = torch.load(checkpoint, weights_only=False)
        assert payload['epoch'] == max(history, key=lambda x:x['val_map'])['epoch']
        assert payload['fit_indices'] == fit.tolist() and payload['validation_indices'] == val.tolist()
        restored = load_model(checkpoint, dset, 'cpu').eval()
        selected.eval()
        torch.testing.assert_close(selected(image,text)['code'],restored(image,text)['code'])
        for handler in list(log.handlers):
            handler.close()
            log.removeHandler(handler)
    print('PASS: HDF5 protocol, warmup/evidence/correction stages, train/eval/checkpoint roundtrip')
    print('PASS: disjoint TRAIN validation, query/db isolation, best-epoch checkpoint selection and restoration')
    print('ALL SELF-TESTS PASSED (synthetic CPU checks; real-data MAP/GPU performance unverified).')


def main():
    args = build_parser().parse_args()
    if args.self_test:
        run_self_tests()
        return
    seed_setting(args.seed)
    dset = load_data(args.dataset, args.data_root, args.data_path)
    configure(args, dset)
    print('Train size: %d, Retrieval size: %d, Query size: %d' % (len(dset.I_tr), len(dset.I_db), len(dset.I_te)))
    print('Image dimension: %d, Text dimension: %d, Label dimension: %d' % (args.image_dim, args.text_dim, args.classes))
    if args.eval_only:
        if not args.checkpoint:
            raise ValueError('--eval_only requires --checkpoint')
        model = load_model(args.checkpoint, dset, args.device)
    else:
        model = train(args, dset)
    if not args.skip_final_eval:
        eval(model, dset, args)


if __name__ == '__main__':
    main()
