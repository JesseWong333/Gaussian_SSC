# standalone evaluation script for the model

import argparse
import datetime
import json
import random
import time
import numpy as np
import torch
from util.yaml_utils import load_yaml
from pathlib import Path
from models import build_model
from datasets import build_dataset
from torch.utils.data import DataLoader
from engine import evaluate

def main(args):
    
    device = torch.device(args.device)
    
    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    model, criterion, postprocessors = build_model(args.model)
    model.to(device)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)
    
    dataset_test = build_dataset(split='test', args=args.dataset)
    data_loader_test = DataLoader(dataset_test, 1,
                                 drop_last=False, 
                                 collate_fn=dataset_test.collate_fn, 
                                 num_workers=args.num_workers)
    test_stats = evaluate(model, criterion, postprocessors,
                                              data_loader_test, device, args.output_dir)
    pass

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument("--configs", "-y", type=str, required=True,
                        help='configs yaml file ')
    parser.add_argument('--model_path', type=str, required=True,
                        help='model path')
    args = parser.parse_args()     
    args = load_yaml(args.configs)

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        
    main(args)
    