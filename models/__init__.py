# from models.gaussian_psc import build as build_gaussian_psc
from models.gaussian_ssc import build as build_gaussian_ssc
from models.gaussian_ssc_w_padding import build as build_gaussian_ssc_w_padding
from models.gaussian_ssc_wo_padding import build as build_gaussian_ssc_wo_padding

def build_model(args):
    if args.type == 'gaussian_psc':
        # return build_gaussian_psc(args)
        pass # todo
    
    elif args.type == 'gaussian_ssc':
        return build_gaussian_ssc(args)
    
    elif args.type == 'gaussian_ssc_w_padding':
        return build_gaussian_ssc_w_padding(args)
    
    elif args.type == 'gaussian_ssc_wo_padding':
        return build_gaussian_ssc_wo_padding(args)
    else:
        raise ValueError(f'model {args.type} not supported')
