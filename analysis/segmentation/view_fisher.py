import argparse
import os
import numpy as np
import torch
import matplotlib
# use non-interactive backend to avoid Qt platform plugin errors and allow saving images
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def load_fisher(path):
    data = torch.load(path, map_location='cpu')
    if isinstance(data, dict):
        return data
    else:
        raise ValueError('Loaded object is not a dict. Expected a dict mapping names->tensors.')


def extract_values(fisher_dict):
    """Recursively extract numeric values from a possibly nested fisher_dict.

    Returns a dict mapping top-level keys -> 1D numpy arrays and a concatenated array
    of all values.
    """
    values_per = {}
    all_vals = []

    def collect(name, obj):
        # name: path-like string of keys, e.g. "0/conv1/weight"
        if obj is None:
            return
        # dict -> recurse
        if isinstance(obj, dict):
            for kk, vv in obj.items():
                collect(f"{name}/{kk}", vv)
            return
        # list/tuple -> recurse
        if isinstance(obj, (list, tuple)):
            for i, vv in enumerate(obj):
                collect(f"{name}/{i}", vv)
            return

        # torch tensor
        if hasattr(obj, 'cpu') and hasattr(obj, 'numpy'):
            try:
                arr = obj.cpu().numpy()
            except Exception:
                arr = np.array(obj)
        else:
            # numpy array or scalar or other sequence
            try:
                arr = np.array(obj)
            except Exception:
                return

        # convert to float array if possible
        try:
            arr = arr.astype(float)
        except Exception:
            # if cannot cast, skip
            return

        vals = arr.flatten()
        root = name.split('/')[0]
        values_per.setdefault(root, []).append(vals)
        all_vals.append(vals)

    for k, v in fisher_dict.items():
        collect(str(k), v)

    # concatenate fragments per top-level key
    for k in list(values_per.keys()):
        parts = values_per[k]
        if parts:
            values_per[k] = np.concatenate(parts)
        else:
            values_per[k] = np.array([])

    all_concat = np.concatenate(all_vals) if all_vals else np.array([])
    return values_per, all_concat


def save_stats(out_dir, all_vals):
    stats = {}
    if all_vals.size == 0:
        stats['count'] = 0
    else:
        stats['count'] = int(all_vals.size)
        stats['mean'] = float(np.mean(all_vals))
        stats['std'] = float(np.std(all_vals))
        stats['median'] = float(np.median(all_vals))
        stats['min'] = float(np.min(all_vals))
        stats['max'] = float(np.max(all_vals))
        for p in (1, 5, 25, 75, 95, 99):
            stats[f'p{p}'] = float(np.percentile(all_vals, p))
    import json
    with open(os.path.join(out_dir, 'fisher_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    return stats


def _prepare_values_for_mode(all_vals, mode, eps):
    if all_vals.size == 0:
        return all_vals
    if mode == 'raw':
        return all_vals
    if mode == 'abs':
        return np.abs(all_vals)
    if mode == 'log10_abs':
        return np.log10(np.abs(all_vals) + eps)
    raise ValueError(f'Unknown mode: {mode}')


def plot_histogram(all_vals, out_dir, bins=200, log_scale=False, mode='raw', eps=1e-12, clip_percentiles=None, log_xlim=None):
    vals = _prepare_values_for_mode(all_vals, mode, eps)
    if vals.size == 0:
        return None
    plt.figure(figsize=(8, 5))
    sns.histplot(vals, bins=bins, kde=False, stat='density')
    xlabel = 'Fisher value'
    if mode == 'abs':
        xlabel = 'abs(Fisher value)'
    elif mode == 'log10_abs':
        xlabel = 'log10(abs(Fisher value) + eps)'
    plt.xlabel(xlabel)
    plt.ylabel('Density')
    if log_scale and mode == 'raw':
        plt.xscale('symlog')
    # for log mode, if explicit log_xlim provided use it; otherwise apply clip percentiles if provided
    if mode == 'log10_abs' and log_xlim is not None:
        plt.xlim(log_xlim[0], log_xlim[1])
    elif clip_percentiles is not None:
        lo, hi = clip_percentiles
        vmin = np.percentile(vals, lo)
        vmax = np.percentile(vals, hi)
        plt.xlim(vmin, vmax)
    plt.title(f'Fisher values distribution ({mode})')
    plt.tight_layout()
    fn = os.path.join(out_dir, f'fisher_histogram_{mode}.png')
    plt.savefig(fn, dpi=200)
    plt.close()
    return fn


def plot_cdf(all_vals, out_dir, mode='raw', eps=1e-12, clip_percentiles=None, log_xlim=None):
    vals = _prepare_values_for_mode(all_vals, mode, eps)
    if vals.size == 0:
        return None
    vals = np.sort(vals)
    cdf = np.arange(1, vals.size + 1) / float(vals.size)
    plt.figure(figsize=(8, 5))
    plt.plot(vals, cdf)
    xlabel = 'Fisher value'
    if mode == 'abs':
        xlabel = 'abs(Fisher value)'
    elif mode == 'log10_abs':
        xlabel = 'log10(abs(Fisher value) + eps)'
    plt.xlabel(xlabel)
    plt.ylabel('CDF')
    if mode == 'log10_abs' and log_xlim is not None:
        plt.xlim(log_xlim[0], log_xlim[1])
    elif clip_percentiles is not None:
        lo, hi = clip_percentiles
        vmin = np.percentile(vals, lo)
        vmax = np.percentile(vals, hi)
        plt.xlim(vmin, vmax)
    plt.title(f'Empirical CDF of Fisher values ({mode})')
    plt.grid(True)
    plt.tight_layout()
    fn = os.path.join(out_dir, f'fisher_cdf_{mode}.png')
    plt.savefig(fn, dpi=200)
    plt.close()
    return fn


def plot_topk_heatmap(values_per, out_dir, topk=1):
    # Find the largest 2D tensor (by size) and plot heatmap(s).
    candidates = []
    for k, v in values_per.items():
        # original shape unknown here; we only have flattened vectors
        # try to reshape back to a near-square for visualization if long
        n = v.size
        if n == 0:
            continue
        candidates.append((k, n))
    if not candidates:
        return []
    # pick topk largest
    candidates.sort(key=lambda x: x[1], reverse=True)
    saved = []
    for name, n in candidates[:topk]:
        vec = values_per[name]
        size = int(np.ceil(np.sqrt(vec.size)))
        # pad with zeros
        pad = size * size - vec.size
        mat = np.pad(vec, (0, pad), mode='constant', constant_values=0.0).reshape(size, size)
        plt.figure(figsize=(6, 6))
        sns.heatmap(mat, cmap='viridis', cbar=True)
        plt.title(f'Heatmap (reshaped) of {name} (padded to {size}x{size})')
        plt.tight_layout()
        fn = os.path.join(out_dir, f'fisher_heatmap_{sanitize_filename(name)}.png')
        plt.savefig(fn, dpi=200)
        plt.close()
        saved.append(fn)
    return saved


def sanitize_filename(s):
    return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in s)[:200]


def main():
    parser = argparse.ArgumentParser(description='Visualize Fisher dict saved by torch.')
    parser.add_argument('--pth', type=str, default=r'E:\Pranet_vo2\snapshots_polyp_gen\PraNet_Res2Net\ewc\20260121_194648\fisher_dict.pth', help='Path to fisher_dict.pth')
    parser.add_argument('--out', type=str, default=None, help='Output directory for plots. If not set, use the folder of --pth')
    parser.add_argument('--bins', type=int, default=200, help='Number of histogram bins')
    parser.add_argument('--log', action='store_true', help='Use symmetric log x scale for histogram (only for raw mode)')
    parser.add_argument('--topk', type=int, default=1, help='Number of largest parameter heatmaps to save')
    parser.add_argument('--mode', type=str, choices=['raw', 'abs', 'log10_abs'], default='log10_abs',
                        help='Visualization mode: raw values, absolute values, or log10(abs(values)+eps). Default: log10_abs')
    parser.add_argument('--eps', type=float, default=1e-12, help='Small epsilon added before log10')
    parser.add_argument('--clip-percentiles', type=float, nargs=2, metavar=('LO','HI'), default=None,
                        help='If set, clip x-axis to these percentiles (e.g. --clip-percentiles 0.1 99.9)')
    parser.add_argument('--log-xlim', type=float, nargs=2, metavar=('LO','HI'), default=[-13.0, 0.0],
                        help='x-axis limits for log10_abs plots (default: -12 0)')
    args = parser.parse_args()

    if not os.path.exists(args.pth):
        raise FileNotFoundError(f"Fisher file not found: {args.pth}")

    # determine output directory: use explicit --out if provided, otherwise same folder as pth
    if args.out:
        out_dir = args.out
    else:
        pth_dir = os.path.dirname(os.path.abspath(args.pth))
        out_dir = pth_dir if pth_dir else os.getcwd()
    os.makedirs(out_dir, exist_ok=True)

    print('Loading', args.pth)
    data = load_fisher(args.pth)
    print('Loaded keys:', list(data.keys())[:20])
    values_per, all_vals = extract_values(data)
    print('Total values:', all_vals.size)

    stats = save_stats(out_dir, all_vals)
    print('Saved stats to', os.path.join(out_dir, 'fisher_stats.json'))

    # generate both raw and log10_abs versions
    modes_to_plot = ['raw', 'log10_abs']
    for mode in modes_to_plot:
        hfn = plot_histogram(all_vals, out_dir, bins=args.bins, log_scale=(args.log and mode=='raw'),
                             mode=mode, eps=args.eps, clip_percentiles=tuple(args.clip_percentiles) if args.clip_percentiles else None,
                             log_xlim=tuple(args.log_xlim) if args.log_xlim else None)
        if hfn:
            print(f'Saved histogram ({mode}) to', hfn)

        cfn = plot_cdf(all_vals, out_dir, mode=mode, eps=args.eps, clip_percentiles=tuple(args.clip_percentiles) if args.clip_percentiles else None,
                       log_xlim=tuple(args.log_xlim) if args.log_xlim else None)
        if cfn:
            print(f'Saved CDF ({mode}) to', cfn)

    heatmap_fns = plot_topk_heatmap(values_per, out_dir, topk=args.topk)
    for f in heatmap_fns:
        print('Saved heatmap to', f)

    print('Done. Plots and stats saved in', out_dir)


if __name__ == '__main__':
    main()
