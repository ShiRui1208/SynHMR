from functools import partial
from multiprocessing import Pool

from tqdm import tqdm


def _call_with_args(args, func):
    return func(*args)


def multi_func(func, max_process_num, total, desc, unzip, *args):
    """Map over one or more equally sized inputs, preserving input order."""
    if not args or any(len(items) != total for items in args):
        raise ValueError('Every input must have exactly total items')
    if not total:
        return []
    if len(args) == 1:
        worker, items = func, args[0]
    else:
        worker, items = partial(_call_with_args, func=func), zip(*args)
    with Pool(min(max_process_num, total)) as pool:
        results = list(tqdm(pool.imap(worker, items), total=total, desc=desc))
    if unzip and isinstance(results[0], tuple):
        return tuple(map(list, zip(*results)))
    return results
