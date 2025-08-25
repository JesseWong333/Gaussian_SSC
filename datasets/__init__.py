from datasets.synthetic_room_dataset import build_synthetic_room

def build_dataset(split, args):
    if args.type == 'synthetic_room':
        args.split = split
        for trans in args.transforms:
            if trans['type'] == 'GridSample':
                trans['mode'] = split
                
        return build_synthetic_room(args)
    else:
        raise ValueError(f'dataset {args.type} not supported')