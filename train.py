import argparse
import warnings
from pathlib import Path
import metric
import numpy as np
import os
import torch
import wandb

from yacs.config import CfgNode
from datasets.synhmr_dataset import collate, SingleFrameDataset
from modules.geometry import rotation_matrix_to_axis_angle
from modules.regressor import Regressor
from modules.gcn import convert_legacy_joint_weights
from modules.loss import Loss
from tools import common, crafter, multiprocess
from tools.util import save_smpl_ply
torch.set_num_threads(1)


def evaluate_rotations(rotmats, gt_poses):
    matrices = torch.from_numpy(rotmats.reshape(-1, 3, 3))
    poses = [rotation_matrix_to_axis_angle(batch).numpy() for batch in matrices.split(24 * 128)]
    metric.output_metric(np.concatenate(poses).reshape(-1, 72), gt_poses.reshape(-1, 72))


class MyTrainer(crafter.Trainer):
    def forward_backward(self, inputs):
        output = self.net(inputs)
        loss, details = self.loss_func(**output)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss before optimizer step')
        loss.backward()
        return details

    def forward_val(self, inputs):
        output = self.net(inputs)
        _, details = self.loss_func(**output)
        return output, details


def select_datasets(cfg, dataset, evaluate):
    """Return the splits used by this run without opening unused data files."""
    name = 'lidarh26m' if dataset == 'lidarcap' else dataset

    def select(section, split):
        selected = section.clone()
        if name and selected.dataset_ids != [f'{name}_{split}']:
            selected.dataset_path = str(Path(selected.dataset_path).parent / name)
            selected.dataset_ids = [f'{name}_{split}']
        return selected

    if evaluate:
        return {'Test': select(cfg.TestDataset, 'test')}

    training = select(cfg.TrainDataset, 'train')
    if 'ValidDataset' in cfg:
        validation = cfg.ValidDataset.clone()
        if not validation.get('dataset_ids'):
            raise ValueError('ValidDataset needs explicit dataset_ids')
        if not validation.get('dataset_path'):
            validation.dataset_path = training.dataset_path
        # Inherit preprocessing options but keep the configured validation IDs and directory.
        for key, value in cfg.get('TestDataset', training).items():
            if key not in validation:
                validation[key] = value

        def paths(section):
            return {(Path(section.dataset_path) / f'{id_}.hdf5').resolve()
                    for id_ in section.dataset_ids}

        if paths(training) & paths(validation):
            raise ValueError('TrainDataset and ValidDataset share an HDF5 file')
        if 'TestDataset' in cfg and paths(validation) & paths(select(cfg.TestDataset, 'test')):
            warnings.warn('ValidDataset shares files with TestDataset. Test results are '
                          'not independent of checkpoint selection.')
    else:
        warnings.warn('No ValidDataset configured. Using TestDataset for validation and '
                      'checkpoint selection. Test results are not independent of model selection.')
        validation = select(cfg.TestDataset, 'test')
    return {'Train': training, 'Valid': validation}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--bs', type=int, default=8,
                        help='input batch size for training (default: 8)')
    parser.add_argument('--eval_bs', type=int, default=16,
                        help='Validation and test batch size (default: 16)')
    parser.add_argument('--threads', type=int, default=4,
                        help='DataLoader worker processes (default: 4)')
    parser.add_argument('--gpu', type=int,
                        default=[0], help='Visible CUDA devices (the model runs on the first one)', nargs='+')
    parser.add_argument('--lr', type=float, default=0.0001,
                        help='Learning rate (default: 0.0001)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs (default: 200)')
    parser.add_argument('--log_interval', type=int, default=100,
                        help='Log training statistics every N batches (default: 100)')
    parser.add_argument('--dataset', type=str.lower,
                        choices=['lidarh26m', 'lidarcap', 'sloper4d', 'humanm3', 'waymov2'],
                        help='Select a dataset under hdf5_file/ (default: use base.yaml)')
    parser.add_argument('--config', default='base.yaml', help='Dataset configuration file')
    parser.add_argument('--num_layers', type=int,
                        help='Transformer decoder layers (default: 6, inferred from checkpoint if given)')
    parser.add_argument('--num_vertices', type=int,
                        help='SMPL template vertices sampled by FPS (default: 256, inferred from checkpoint if given)')
    parser.add_argument('--debug', action='store_true', help='Run W&B offline')
    parser.add_argument('--eval', default=False, action='store_true',
                        help='Evaluate a saved model')

    parser.add_argument('--visual', default=False, action='store_true',
                        help='Export predicted meshes as PLY files during evaluation')

    parser.add_argument('--ckpt_path', type=str, default=None,
                        help='Checkpoint for evaluation or model initialization')

    parser.add_argument('--project', type=str, default='test-project')
    parser.add_argument('--entity', type=str, default=None)

    args = parser.parse_args()

    for option in ('bs', 'eval_bs', 'epochs', 'log_interval'):
        if getattr(args, option) < 1:
            parser.error(f'--{option} must be positive')
    if args.threads < 0 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('--threads must be nonnegative and --lr must be finite and positive')
    if args.eval and not args.ckpt_path:
        parser.error('--eval requires --ckpt_path')
    if args.ckpt_path and not Path(args.ckpt_path).is_file():
        parser.error(f'Checkpoint not found: {args.ckpt_path}')
    if args.visual and not args.eval:
        parser.error('--visual requires --eval')
    if args.num_layers is not None and args.num_layers < 1:
        parser.error('--num_layers must be positive')
    if args.num_vertices is not None and not 1 <= args.num_vertices <= 6890:
        parser.error('--num_vertices must be between 1 and 6890')

    state = None
    if args.ckpt_path:
        state = torch.load(args.ckpt_path, map_location='cpu')['state_dict']
        state = convert_legacy_joint_weights(state)
        layers = {key.split('.')[2] for key in state if key.startswith('transformer.layers.')}
        if not layers or 'vertex_embedding.weight' not in state:
            parser.error('Checkpoint is missing decoder or vertex embedding weights')
        vertices = state['vertex_embedding.weight'].size(0)
        if args.num_layers not in (None, len(layers)):
            parser.error(f'Checkpoint requires --num_layers {len(layers)}')
        if args.num_vertices not in (None, vertices):
            parser.error(f'Checkpoint requires --num_vertices {vertices}')
        args.num_layers = len(layers)
        args.num_vertices = vertices
    else:
        args.num_layers = args.num_layers or 6
        args.num_vertices = args.num_vertices or 256
    print(f'Transformer layers: {args.num_layers}, SMPL FPS vertices: {args.num_vertices}')

    if not common.torch_set_gpu(args.gpu) or not torch.cuda.is_available():
        parser.error('SynHMR requires a CUDA GPU for PointNet++ and SMPL.')
    common.make_reproducible(True, 0)

    with open(args.config) as config_file:
        cfg = CfgNode.load_cfg(config_file)
    sections = select_datasets(cfg, args.dataset, args.eval)
    loader = {}
    for split, section in sections.items():
        for dataset_id in section.dataset_ids:
            path = Path(section.dataset_path) / f'{dataset_id}.hdf5'
            if not path.is_file():
                parser.error(f'Dataset not found: {path}. Check --dataset and {args.config}.')
            print(f'{split}: {path}')
        loader[split] = torch.utils.data.DataLoader(
            SingleFrameDataset(section), batch_size=args.bs if split == 'Train' else args.eval_bs,
            shuffle=split == 'Train', num_workers=args.threads, pin_memory=True, collate_fn=collate)

    if not args.eval:
        if args.debug:
            os.environ['WANDB_MODE'] = 'offline'
        os.environ.setdefault('WANDB_MODE', 'offline')
        wandb.init(project=args.project, entity=args.entity, config=vars(args))
        run_dir = Path(wandb.run.dir).parent.name
        run_name = run_dir if wandb.run.id in run_dir else wandb.run.id
        model_dir = os.path.join('output', run_name, 'model')
        os.makedirs(model_dir, exist_ok=True)
        print(f'Checkpoint directory: {model_dir}')

    net = Regressor(num_layers=args.num_layers, num_vertices=args.num_vertices)
    if state is not None:
        net.load_state_dict(state, strict=True)
        print(f'Loaded {args.ckpt_path}')
    # Bind the optimizer to the final CUDA parameters.
    net = net.cuda()
    loss = Loss().cuda()

    optimizer = None
    if not args.eval:
        optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad],
                                     lr=args.lr, weight_decay=1e-4)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'min', factor=0.9, patience=1, threshold=0.01,
            threshold_mode='rel', min_lr=3e-8)

    train = MyTrainer(net, loader, loss, optimizer)

    if args.eval:
        if args.visual:
            dataset_name = Path(sections['Test'].dataset_path).name
            checkpoint = Path(args.ckpt_path)
            visual_dir = os.path.join('visual', checkpoint.parent.parent.name, checkpoint.stem, dataset_name)
            os.makedirs(visual_dir, exist_ok=True)

            final_loss, pred_rotmats, gt_poses, pred_vertices = train(
                epoch=1, train=False, test=True, visual=True)

            n = len(pred_vertices)
            filenames = [os.path.join(
                visual_dir, '{}.ply'.format(i + 1)) for i in range(n)]
            multiprocess.multi_func(save_smpl_ply, min(n, max(1, args.threads)), len(
                pred_vertices), 'saving ply', False, pred_vertices, filenames)

        else:
            final_loss, pred_rotmats, gt_poses = train(
                epoch=1, train=False, visual=False, test=True)

        print('EVAL LOSS', final_loss['loss'])

        evaluate_rotations(pred_rotmats, gt_poses)

    else:
        # Training loop
        mintloss = float('inf')
        minvloss = float('inf')
        for epoch in range(1, args.epochs + 1):
            print('')

            train_loss_dict = train(epoch)

            val_loss_dict, val_pred_rotmats, val_gt_poses = train(epoch, train=False)

            train_loss_log = {'train' + k: v for k,
                              v in train_loss_dict.items()}
            val_loss_log = {'val' + k: v for k, v in val_loss_dict.items()}
            epoch_logs = train_loss_log
            epoch_logs.update(val_loss_log)
            wandb.log(epoch_logs)

            print(f"\n[Epoch {epoch}] Calculating validation metrics...")

            print('VALID LOSS', val_loss_dict['loss'])
            evaluate_rotations(val_pred_rotmats, val_gt_poses)

            # Track the lowest training and validation losses separately.
            if train_loss_dict['loss'] <= mintloss:
                mintloss = train_loss_dict['loss']
                best_save = os.path.join(model_dir, 'best-train-loss.pth')
                torch.save({'state_dict': net.state_dict()}, best_save)
                common.hint(f"Saving best train loss model at epoch {epoch}")
            if val_loss_dict['loss'] <= minvloss:
                minvloss = val_loss_dict['loss']
                best_save = os.path.join(model_dir, 'best-valid-loss.pth')
                torch.save({'state_dict': net.state_dict()}, best_save)
                common.hint(f"Saving best valid loss model at epoch {epoch}")

            common.clean_summary(wandb.run.summary)
            wandb.run.summary["best_train_loss"] = mintloss
            wandb.run.summary["best_valid_loss"] = minvloss

            # The learning rate follows training loss.
            scheduler.step(train_loss_dict['loss'])
