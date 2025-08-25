# from models.gaussian_psc import build as build_gaussian_psc
from models.gaussian_ssc import build as build_gaussian_ssc
from models.gaussian_ssc_wo_query import build as build_gaussian_ssc_wo_query


def build_model(args):
    if args.type == 'gaussian_psc':
        # return build_gaussian_psc(args)
        pass # todo
    
    elif args.type == 'gaussian_ssc':
        return build_gaussian_ssc(args)
    
    elif args.type == 'gaussian_ssc_no_query':
        return build_gaussian_ssc_wo_query(args)
    
    else:
        raise ValueError(f'model {args.type} not supported')
