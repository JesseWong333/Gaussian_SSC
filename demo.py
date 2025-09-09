
import argparse
import datetime
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

import open3d.core as o3c

from util.yaml_utils import load_yaml
import util.misc as utils
from datasets import build_dataset
from engine import evaluate, train_one_epoch
from models import build_model

def main(args):
    utils.init_distributed_mode(args)
    print("git:\n  {}\n".format(utils.get_sha()))

    print(args)
    
    assert not args.distributed

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model, criterion, postprocessors = build_model(args.model)
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    args.dataset.transforms.pop(0) 
    dataset_val = build_dataset(split='val', args=args.dataset)
    dataset_test = build_dataset(split='test', args=args.dataset)

    if args.distributed:
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
        sampler_test = DistributedSampler(dataset_test, shuffle=False)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    data_loader_test = DataLoader(dataset_test, 1, sampler=sampler_test,
                                 drop_last=False, collate_fn=dataset_test.collate_fn, num_workers=1)

    args.pretrain = "./exp/gaussian_ssc_continue/checkpoint0299.pth"
    if args.pretrain is not None:
        checkpoint = torch.load(args.pretrain, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
    
    output_dir = Path(args.output_dir)

    print("Start training")
    start_time = time.time()
    for samples in data_loader_test:
        samples = {k: samples[k].to(device) for k in samples}
        out = model(samples)
        
        out = out.permute(0, 2, 1).squeeze(0)
        rendering_result = out.argmax(dim=-1)
        rendering_result = rendering_result.reshape(-1, 16, 16, 16).detach().cpu().numpy()  # N, 16, 16, 16
        rendering_result = rendering_result.astype(np.int8) 
        
        hashmap = o3c.HashMap(50000,
                    key_dtype=o3c.int64,
                    key_element_shape=(3),
                    # value_dtype=(o3c.float32),  # 多个元素加s 
                    value_dtype=(o3c.int8),
                    value_element_shape=(16, 16, 16),  # 每个格子4096， 对应cuda线程256*16
                    device=o3c.Device("cpu:0"))

        block_coords = samples['gt_grid_coord'].cpu().numpy()
        hashmap.insert(block_coords, rendering_result)  # 插入数据
        hashmap.save("./samples/sparse_voxel_gaussian_rendering_nerual.npz") 
                
        pass
      

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument("--configs", "-y", type=str, required=True,
                        help='configs yaml file ')

    args = parser.parse_args()     
    args = load_yaml(args.configs)
    
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        
    main(args)
