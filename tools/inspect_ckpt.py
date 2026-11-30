#!/usr/bin/env python3
"""Dump mmengine checkpoint metadata without unpickling arbitrary objects.

    /home/tyx/mmdet_env/bin/python -I tools/inspect_ckpt.py \
        /home/tyx/下载/a.pth /home/tyx/下载/b.pth

Uses torch.load(weights_only=True) plus an allowlist of the metadata types
mmengine stores next to the tensors.  The embedded config is read as text and
never executed.
"""
import inspect
import math
import os
import re
import sys

# Run under ``python -I`` so nothing planted next to the checkpoint or in the
# cwd can be imported; torch only needs this one dependency from user site.
_USER_SITE = '/home/tyx/.local/lib/python3.10/site-packages'
if os.path.isdir(_USER_SITE) and _USER_SITE not in sys.path:
    sys.path.append(_USER_SITE)

import numpy as np
import torch
from mmengine.logging.history_buffer import HistoryBuffer


def allow_metadata_types():
    import numpy.core.multiarray as _ma
    globals_ = [HistoryBuffer, _ma._reconstruct, _ma.scalar, np.ndarray,
                np.dtype, getattr]
    try:
        import numpy._core.multiarray as _ma2
        globals_ += [_ma2._reconstruct, _ma2.scalar]
    except Exception:
        pass
    import numpy.dtypes as ndt
    globals_ += [c for _, c in inspect.getmembers(ndt, inspect.isclass)]
    torch.serialization.add_safe_globals(globals_)


def cfg_fields(text):
    """Pull a few top-level constants out of the config source text."""
    fields = {}
    for key in ('work_dir', 'data_root', 'max_epochs', 'num_classes',
                'load_from', 'batch_size', 'base_lr'):
        m = re.search(rf'^{key}\s*=\s*(.+)$', text, re.M)
        if m:
            fields[key] = m.group(1).strip()
    m = re.search(r"classes\s*=\s*\((.*?)\)", text, re.S)
    if m:
        names = re.findall(r"'([^']+)'", m.group(1))
        fields['classes'] = names
    return fields


def history_summary(buf):
    data = []
    for value in getattr(buf, 'data', []):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size:
            data.append(float(arr[0]))
    if not data:
        return 'empty'
    return (f'n={len(data)} first={data[0]:.4g} last={data[-1]:.4g} '
            f'min={min(data):.4g}')


def summarize(path):
    print('=' * 78)
    print(path)
    ckpt = torch.load(path, map_location='cpu', weights_only=True,
                      mmap=True)
    print('top-level:', sorted(ckpt.keys()))
    meta = ckpt.get('meta') or {}
    print('meta keys:', sorted(meta.keys()))
    for key in ('epoch', 'iter', 'time', 'dataset_meta'):
        if key in meta and key != 'cfg':
            value = meta[key]
            if isinstance(value, dict):
                value = {k: v for k, v in value.items()
                         if k in ('CLASSES', 'classes')}
            print(f'meta[{key}] = {value}')
    cfg_text = meta.get('cfg')
    if isinstance(cfg_text, str):
        print('cfg length:', len(cfg_text))
        for k, v in cfg_fields(cfg_text).items():
            print(f'  {k} = {v}')
    else:
        print('cfg: none')

    hub = ckpt.get('message_hub') or {}
    if hub:
        print('message_hub:')
        for group, items in hub.items():
            if not isinstance(items, dict):
                continue
            for name, buf in items.items():
                if isinstance(buf, HistoryBuffer):
                    print(f'  {group}/{name}: {history_summary(buf)}')

    state = ckpt.get('state_dict') or {}
    n_params = sum(v.numel() for v in state.values()
                   if torch.is_tensor(v))
    print(f'state_dict tensors: {len(state)}, elements: {n_params:,}')
    prefixes = {}
    for key in state:
        top = key.split('.')[0]
        prefixes[top] = prefixes.get(top, 0) + 1
    print('state_dict top-level groups:',
          ', '.join(f'{k}({v})' for k, v in sorted(prefixes.items())))
    for key in ('ema', 'optimizer', 'param_schedulers', 'message_hub'):
        if key in ckpt and key != 'message_hub':
            print(f'has {key}: yes')


def main():
    allow_metadata_types()
    for path in sys.argv[1:]:
        summarize(path)


if __name__ == '__main__':
    main()
