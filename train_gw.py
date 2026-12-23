#coding=utf-8
# CSD-MM pretraining with entropic Gromov-Wasserstein (GW-OT).
# Coupling T is optimized (Sinkhorn + conditional gradient), not a fixed pairing.
# Launch:
#   torchrun --standalone --nproc_per_node=2 train_gw.py --dataname ... --train_file ... --test_file ...
#   CUDA_VISIBLE_DEVICES=0 python train_gw.py ...   # single GPU also works
import argparse
import os
import sys
import time
import logging
import random
import csv
import datetime
import numpy as np
from collections import OrderedDict

import torch
import torch.optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

import mmformer_moe2
from data.transforms import *
from data.datasets_nii import Brats_loadall_nii, Brats_loadall_test_nii
from data.data_utils import init_fn
from utils import Parser, criterions
from utils.parser import setup
from utils.lr_scheduler import LR_Scheduler, MultiEpochsDataLoader
from predict import AverageMeter, test_softmax
from ot.gw_ot import entropic_gw_loss  # [GW-OT]

os.environ.setdefault('TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC', '7200')
os.environ.setdefault('NCCL_TIMEOUT', '7200')

parser = argparse.ArgumentParser(description='CSD-MM pretraining (true GW-OT, DDP)')
parser.add_argument('-batch_size', '--batch_size', default=1, type=int,
                    help='Batch size per GPU (DDP).')
parser.add_argument('--dataname', required=True, type=str)
parser.add_argument('--train_file', required=True, type=str)
parser.add_argument('--test_file', required=True, type=str)
parser.add_argument('--ood_root', default='', type=str)
parser.add_argument('--ood_test_file', default='', type=str)
parser.add_argument('--savepath', default='./output/pth_gwot', type=str)
parser.add_argument('--csv_path', default='./output/csv/moegwot.csv', type=str)
parser.add_argument('--resume', default='', type=str)
parser.add_argument('--pretrain', default=None, type=str)
parser.add_argument('--eval_ckpt', default='', type=str)
parser.add_argument('--num_cls', default=4, type=int)
parser.add_argument('--lr', default=2e-4, type=float)
parser.add_argument('--weight_decay', default=1e-4, type=float)
parser.add_argument('--num_epochs', default=1000, type=int)
parser.add_argument('--iter_per_epoch', default=110, type=int)
parser.add_argument('--region_fusion_start_epoch', default=100, type=int)
parser.add_argument('--seed', default=1024, type=int)
parser.add_argument('--num_workers', default=4, type=int, help='per-rank dataloader workers')
parser.add_argument('--crop_size', default=80, type=int)
parser.add_argument('--rotate_angle', default=10, type=float)
parser.add_argument('--intensity_shift', default=0.1, type=float)
parser.add_argument('--rou_var_weight', default=0.01, type=float)
parser.add_argument('--rou_entro_weight', default=0.005, type=float)
# [GW-OT] hyperparameters
parser.add_argument('--gw_loss_weight', default=1.0, type=float)
parser.add_argument('--gw_eps', default=0.05, type=float)
parser.add_argument('--gw_sinkhorn_iters', default=30, type=int)
parser.add_argument('--gw_cg_iters', default=5, type=int)
parser.add_argument('--gw_cg_sinkhorn_iters', default=20, type=int)
parser.add_argument('--gw_no_feat_init', dest='gw_use_feat_init', action='store_false')
parser.add_argument('--gw_no_normalize', dest='gw_normalize_dist', action='store_false')
parser.add_argument('--local_rank', default=-1, type=int,
                    help='Unused with torchrun; kept for compatibility')

masks = [[True, True, True, True]]
mask_name = ['flairt1cet1t2']

# keypoints: ncr / edema / enhan
_GW_KP_CFG = (
    (150, 300),
    (300, 600),
    (120, 250),
)


def _is_main(rank):
    return rank == 0


def _setup_logging(rank, savepath):
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    fmt = '%(asctime)s - %(levelname)s - %(message)s'
    os.makedirs(savepath, exist_ok=True)
    if _is_main(rank):
        logging.basicConfig(
            level=logging.INFO, format=fmt, force=True,
            handlers=[
                logging.FileHandler(os.path.join(savepath, 'train.log')),
                logging.StreamHandler(sys.stdout),
            ],
        )
    else:
        logging.basicConfig(
            level=logging.WARNING, format=fmt, force=True,
            handlers=[logging.FileHandler(os.path.join(savepath, f'train_rank{rank}.log'))],
        )


def _strip_module_prefix(state):
    return OrderedDict((k[7:] if k.startswith('module.') else k, v) for k, v in state.items())


def _sample_feats_at_kps(feat_b, kp):
    """feat_b: [C, H, W, D]; kp: [N, 3] (d, h, w) -> [N, C]."""
    kp = kp.long().to(feat_b.device)
    d_idx, h_idx, w_idx = kp[:, 0], kp[:, 1], kp[:, 2]
    sampled = feat_b[:, h_idx, w_idx, d_idx]  # [C, N]
    return sampled.t().contiguous()           # [N, C]


def compute_true_gw_loss(model_core, de_x1, de_cats, boundaries, bis, device, args):
    """Same structure as mmformer_moe2.compute_gw_loss, with
    elementwise (d_x1 - d_cat)**2 MSE replaced by transport-optimized entropic GW.
    """
    gw_losses = []
    B = de_x1.size(0)
    for cat_idx, de_cat in enumerate(de_cats):
        n_bp, n_ip = _GW_KP_CFG[cat_idx]
        kp_list = model_core.extract_keypoints_from_masks(
            boundaries[cat_idx], bis[cat_idx],
            num_boundary_points=n_bp,
            num_interior_points=n_ip,
            device=device,
        )
        cat_gw = []
        for b in range(B):
            kp = kp_list[b]
            if kp.numel() == 0:
                continue
            f_x1 = _sample_feats_at_kps(de_x1[b], kp)
            f_cat = _sample_feats_at_kps(de_cat[b], kp)
            if f_x1.size(0) < 2:
                continue
            d_x1 = torch.cdist(f_x1, f_x1)
            d_cat = torch.cdist(f_cat, f_cat)
            if args.gw_normalize_dist:
                d_x1 = d_x1 / d_x1.mean().clamp_min(1e-8)
                d_cat = d_cat / d_cat.mean().clamp_min(1e-8)
            # ---- MSE -> transport-optimized GW ----
            gw_loss_b = entropic_gw_loss(
                d_x1, d_cat,
                feats1=f_x1 if args.gw_use_feat_init else None,
                feats2=f_cat if args.gw_use_feat_init else None,
                eps=args.gw_eps,
                sinkhorn_iters=args.gw_sinkhorn_iters,
                cg_iters=args.gw_cg_iters,
                cg_sinkhorn_iters=args.gw_cg_sinkhorn_iters,
            )
            cat_gw.append(gw_loss_b)
        if cat_gw:
            gw_losses.append(sum(cat_gw) / len(cat_gw))
        else:
            gw_losses.append(torch.tensor(0.0, device=device))
    if not gw_losses:
        return torch.tensor(0.0, device=device)
    return sum(gw_losses) / len(gw_losses)


def main():
    args = parser.parse_args()
    cs = int(args.crop_size)
    args.train_transforms = (
        f'Compose([RandCrop3D(({cs},{cs},{cs})), RandomRotion({int(args.rotate_angle)}), '
        f'RandomIntensityChange(({args.intensity_shift},{args.intensity_shift})), '
        f'RandomFlip(0), NumpyType((np.float32, np.int64)),])'
    )
    args.test_transforms = 'Compose([NumpyType((np.float32, np.int64)),])'

    # torchrun env vars; single-process fallback
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if world_size > 1:
        dist.init_process_group(backend='nccl', timeout=datetime.timedelta(hours=2))
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        torch.cuda.set_device(0)
        device = torch.device('cuda', 0)
        local_rank = 0
        rank = 0

    if _is_main(rank):
        setup(args, 'training')
    else:
        os.makedirs(args.savepath, exist_ok=True)
    _setup_logging(rank, args.savepath)

    ##########setting seed
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    ##########setting models
    num_cls = args.num_cls
    model = mmformer_moe2.Model(num_cls=num_cls)
    model.return_otnet_train = True  # [GW-OT] forward returns de_xs features
    model = model.to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True)
    else:
        # Keep .module access consistent (old DP ckpt module. prefix)
        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.module = m
            def forward(self, *a, **k):
                return self.module(*a, **k)
            def state_dict(self, *a, **k):
                return OrderedDict((f'module.{k}', v) for k, v in self.module.state_dict(*a, **k).items())
            def load_state_dict(self, state, strict=True):
                return self.module.load_state_dict(_strip_module_prefix(state), strict=strict)
            def train(self, mode=True):
                self.module.train(mode); return self
            def eval(self):
                self.module.eval(); return self
            def parameters(self, recurse=True):
                return self.module.parameters(recurse=recurse)
        model = _Wrap(model)

    model.module.return_otnet_train = True
    if _is_main(rank):
        print(model.module)

    ##########Setting learning schedule and optimizer
    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)
    optimizer = torch.optim.Adam(
        [{'params': model.parameters(), 'lr': args.lr, 'weight_decay': args.weight_decay}],
        betas=(0.9, 0.999), eps=1e-08, amsgrad=True,
    )

    if args.pretrain:
        ckpt = torch.load(args.pretrain, map_location='cpu')
        state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        if _is_main(rank):
            logging.info('Loaded pretrain from %s', args.pretrain)

    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'])
        if 'optim_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optim_dict'])
        start_epoch = int(checkpoint.get('epoch', -1)) + 1
        if _is_main(rank):
            logging.info('Resume from epoch %d (%s)', start_epoch, args.resume)

    ##########Setting data
    if _is_main(rank):
        logging.info(str(args))
        logging.info('DDP world_size=%d local_rank=%d', world_size, local_rank)
    train_set = Brats_loadall_nii(transforms=args.train_transforms, root=args.dataname,
                                  num_cls=num_cls, train_file=args.train_file)
    train_sampler = None
    if world_size > 1:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size,
                                           rank=rank, shuffle=True)
    train_loader = MultiEpochsDataLoader(
        dataset=train_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        worker_init_fn=init_fn,
    )

    writer = None
    test_loader1 = None
    test_loader2 = None
    if _is_main(rank):
        os.makedirs(os.path.dirname(os.path.abspath(args.csv_path)) or '.', exist_ok=True)
        writer = SummaryWriter(os.path.join(args.savepath, 'summary'))
        test_set1 = Brats_loadall_test_nii(transforms=args.test_transforms, root=args.dataname,
                                           test_file=args.test_file)
        test_loader1 = MultiEpochsDataLoader(dataset=test_set1, batch_size=1, shuffle=False,
                                             num_workers=0, pin_memory=True)
        if args.ood_root and args.ood_test_file:
            test_set2 = Brats_loadall_test_nii(transforms=args.test_transforms, root=args.ood_root,
                                               test_file=args.ood_test_file)
            test_loader2 = MultiEpochsDataLoader(dataset=test_set2, batch_size=1, shuffle=False,
                                                 num_workers=0, pin_memory=True)

    #########Training
    start = time.time()
    torch.set_grad_enabled(True)
    if _is_main(rank):
        logging.info('#############training (true GW-OT, DDP)############')
        logging.info('GW-OT: weight=%.4f eps=%.3f cg_iters=%d sinkhorn=%d feat_init=%s norm=%s start_epoch=%d',
                     args.gw_loss_weight, args.gw_eps, args.gw_cg_iters, args.gw_sinkhorn_iters,
                     args.gw_use_feat_init, args.gw_normalize_dist, args.region_fusion_start_epoch)
    iter_per_epoch = args.iter_per_epoch
    train_iter = iter(train_loader)

    for epoch in range(start_epoch, args.num_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        step_lr = lr_schedule(optimizer, epoch)
        if writer is not None:
            writer.add_scalar('lr', step_lr, global_step=(epoch + 1))
        b = time.time()
        for i in range(iter_per_epoch):
            if _is_main(rank):
                print(f'开始训练{i}/{epoch}/{args.num_epochs}')
            step = (i + 1) + epoch * iter_per_epoch
            ###Data load
            try:
                data = next(train_iter)
            except Exception:
                train_iter = iter(train_loader)
                data = next(train_iter)
            x, target, boundarys, mask = data[:4]
            x = x.to(device, non_blocking=True)
            for t_i in range(5):
                target[t_i] = target[t_i].to(device, non_blocking=True)
            # DDP does not scatter like DP; boundary must be moved to device explicitly
            if isinstance(boundarys, (list, tuple)):
                boundarys = tuple(bd.to(device, non_blocking=True) for bd in boundarys)
            else:
                boundarys = boundarys.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            bis = (target[2], target[3], target[4])

            model.module.is_training = True
            model.module.return_otnet_train = True  # [GW-OT]
            fuse_pred, sep_preds, prm_preds, bi_masks, rou_logits, de_xs = model(
                x, boundarys, bis, mask
            )
            de_x1, de_bg, de_ncr, de_edema, de_enhan = de_xs

            ###Loss compute
            fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred, target[0], num_cls=num_cls)
            fuse_dice_loss = criterions.dice_loss(fuse_pred, target[0], num_cls=num_cls)
            fuse_loss = fuse_cross_loss + fuse_dice_loss

            sep_cross_loss = torch.zeros(1, device=device)
            sep_dice_loss = torch.zeros(1, device=device)
            for sep_pred in sep_preds:
                sep_cross_loss += criterions.softmax_weighted_loss(sep_pred, target[0], num_cls=num_cls)
                sep_dice_loss += criterions.dice_loss(sep_pred, target[0], num_cls=num_cls)
            sep_loss = sep_cross_loss + sep_dice_loss

            prm_cross_loss = torch.zeros(1, device=device)
            prm_dice_loss = torch.zeros(1, device=device)
            for prm_pred in prm_preds:
                prm_cross_loss += criterions.softmax_weighted_loss(prm_pred, target[0], num_cls=num_cls)
                prm_dice_loss += criterions.dice_loss(prm_pred, target[0], num_cls=num_cls)
            prm_loss = prm_cross_loss + prm_dice_loss

            bi_cross_loss = torch.zeros(1, device=device)
            bi_dice_loss = torch.zeros(1, device=device)
            j = 1
            for bi_pred in bi_masks:
                bi_cross_loss += criterions.softmax_weighted_loss(bi_pred, target[j], num_cls=num_cls)
                bi_dice_loss += criterions.dice_loss(bi_pred, target[j], num_cls=num_cls)
                j += 1
            bi_loss = bi_cross_loss + bi_dice_loss

            rou_var_loss = torch.zeros(1, device=device)
            rou_entro_loss = torch.zeros(1, device=device)
            for rou_pred in rou_logits:
                rou_var_loss += rou_pred.var(dim=-1).mean()
                rou_softmax = F.softmax(rou_pred, dim=-1)
                rou_entro_loss += -(rou_softmax * torch.log(rou_softmax + 1e-9)).sum(dim=-1).mean()
            rou_loss = args.rou_var_weight * rou_var_loss + args.rou_entro_weight * rou_entro_loss

            # [GW-OT] compute true GW loss outside the model
            gw_loss = compute_true_gw_loss(
                model.module, de_x1, (de_ncr, de_edema, de_enhan),
                boundarys, bis, device, args,
            ) * args.gw_loss_weight
            if isinstance(gw_loss, torch.Tensor) and gw_loss.dim() > 0:
                gw_loss = gw_loss.mean()
            if epoch < args.region_fusion_start_epoch:
                loss = fuse_loss * 0.0 + sep_loss + prm_loss + bi_loss + rou_loss + gw_loss * 0.0
            else:
                loss = fuse_loss + sep_loss + prm_loss + bi_loss + rou_loss + gw_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ###log (rank0 only)
            if writer is not None:
                writer.add_scalar('loss', loss.item(), global_step=step)
                writer.add_scalar('fuse_cross_loss', fuse_cross_loss.item(), global_step=step)
                writer.add_scalar('fuse_dice_loss', fuse_dice_loss.item(), global_step=step)
                writer.add_scalar('sep_cross_loss', sep_cross_loss.item(), global_step=step)
                writer.add_scalar('sep_dice_loss', sep_dice_loss.item(), global_step=step)
                writer.add_scalar('prm_cross_loss', prm_cross_loss.item(), global_step=step)
                writer.add_scalar('prm_dice_loss', prm_dice_loss.item(), global_step=step)
                writer.add_scalar('bi_cross_loss', bi_cross_loss.item(), global_step=step)
                writer.add_scalar('bi_dice_loss', bi_dice_loss.item(), global_step=step)
                writer.add_scalar('rou_var_loss', rou_var_loss.item(), global_step=step)
                writer.add_scalar('rou_entrp_loss', rou_entro_loss.item(), global_step=step)
                writer.add_scalar('gw_loss', gw_loss.item(), global_step=step)

            if _is_main(rank):
                msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format(
                    (epoch + 1), args.num_epochs, (i + 1), iter_per_epoch, loss.item())
                msg += 'fusecross:{:.4f}, fusedice:{:.4f},'.format(fuse_cross_loss.item(), fuse_dice_loss.item())
                msg += 'sepcross:{:.4f}, sepdice:{:.4f},'.format(sep_cross_loss.item(), sep_dice_loss.item())
                msg += 'prmcross:{:.4f}, prmdice:{:.4f},'.format(prm_cross_loss.item(), prm_dice_loss.item())
                msg += 'bicross:{:.4f}, bidice:{:.4f},'.format(bi_cross_loss.item(), bi_dice_loss.item())
                msg += 'rouvar:{:.4f}, rouentro:{:.4f},'.format(rou_var_loss.item(), rou_entro_loss.item())
                msg += 'gwloss:{:.4f},'.format(gw_loss.item())
                logging.info(msg)

        if _is_main(rank):
            print(f'结束第{epoch}个训练')
            logging.info('train time per epoch: {}'.format(time.time() - b))
            ##########model save
            file_name = os.path.join(args.savepath, 'model_full_moe_gwot.pth')
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optim_dict': optimizer.state_dict(),
                'args': vars(args),
            }, file_name)

        if world_size > 1:
            dist.barrier()

        if _is_main(rank) and (epoch + 1) > 190 and (epoch + 1) % 100 == 0:
            file_name1 = os.path.join(args.savepath, 'model_full_moe_gwot_{}.pth'.format(epoch + 1))
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optim_dict': optimizer.state_dict(),
                'args': vars(args),
            }, file_name1)
            ##########Evaluate the last epoch model
            test_score1 = AverageMeter()
            test_score2 = AverageMeter()
            checkpoint = torch.load(file_name1, map_location='cpu')
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            class_names = ['whole', 'core', 'enhancing', 'enhancing_postpro',
                           'ncr_net', 'edema', 'enhancing']
            with torch.no_grad():
                logging.info('###########test set wi/wo postprocess###########')
                for mi, msk in enumerate(masks[::-1]):
                    logging.info('{}'.format(mask_name[::-1][mi]))
                    # [GW-OT] test_softmax returns (dice, hd95)
                    dice_score, _hd95 = test_softmax(
                        test_loader1, model, dataname=args.dataname, feature_mask=msk,
                    )
                    test_score1.update(dice_score)
                if test_loader2 is not None:
                    for mi, msk in enumerate(masks[::-1]):
                        logging.info('{}'.format(mask_name[::-1][mi]))
                        dice_score, _hd95 = test_softmax(
                            test_loader2, model,
                            dataname=args.ood_root or args.dataname, feature_mask=msk,
                        )
                        test_score2.update(dice_score)

            write_header = not os.path.exists(args.csv_path)
            with open(args.csv_path, 'a', newline='') as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(['epoch'] + class_names)
                w.writerow([epoch + 1] + test_score1.avg.tolist())
                if test_loader2 is not None:
                    w.writerow([epoch + 1] + test_score2.avg.tolist())

            # Restore train mode so BN/dropout do not stay in eval
            model.train()
            model.module.is_training = True
            model.module.return_otnet_train = True

        if world_size > 1:
            dist.barrier()

    if _is_main(rank):
        logging.info('total time: {:.4f} hours'.format((time.time() - start) / 3600))

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
