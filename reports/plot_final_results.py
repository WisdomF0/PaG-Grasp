"""Same-split quantitative and qualitative figures for the final Dense study."""

import argparse
import hashlib
import json
import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import torch

from pag_grasp.data import GraspDataset
from pag_grasp.model import PaGGraspHeads


LABELS = {
    'O0': 'Selected Dense',
    'blind': 'Language-blind',
    'mask': 'Mask loss (weight 1)',
    'O0long': '12-epoch no-depth',
    'O1w': 'Depth (weight 0.01)',
    'O1s': 'Depth (weight 4)',
}
COLORS = {
    'O0': '#087E8B', 'blind': '#737B83', 'mask': '#C88B1B',
    'O0long': '#3B70A4', 'O1w': '#A65C8E', 'O1s': '#C45B42',
}
PREDICTIONS = {
    'O0': 'reports/dense_final_original.jsonl',
    'blind': 'docs/logs/figures/blind_final_predictions.jsonl',
    'mask': 'docs/logs/figures/mask_final_predictions.jsonl',
    'O0long': 'reports/dense_final_long.jsonl',
    'O1w': 'reports/dense_final_weak.jsonl',
    'O1s': 'reports/dense_final_strong.jsonl',
}
MANIFEST_SHA = 'dda8518367c670c47dff83697f7cff9140c0f328e222049fd3f2448acaff858a'
PAIRS_SHA = '30df42ef02948cdb5e4849c36aee25f93ebcd1fd34bbf6b4e2876f7121fc7616'


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def validate_files(args):
    for path, expected in ((args.manifest, MANIFEST_SHA), (args.pairs, PAIRS_SHA)):
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Fixed split changed: {path}: {actual}')


def summarize(args, out):
    pairs = read_jsonl(args.pairs)
    data = {name: {r['key']: r for r in read_jsonl(path)} for name, path in PREDICTIONS.items()}
    keys = set(data['O0'])
    if len(keys) != 2754 or len(pairs) != 2298:
        raise ValueError('Final-test denominator changed')
    if any(set(records) != keys for records in data.values()):
        raise ValueError('Prediction key sets differ')
    scenes = sorted({r['scene_id'] for r in data['O0'].values()})
    if len(scenes) != 500:
        raise ValueError('Final-test scene denominator changed')
    by_scene = {scene: i for i, scene in enumerate(scenes)}
    prompt_count = np.zeros(len(scenes), dtype=np.int32)
    pair_count = np.zeros(len(scenes), dtype=np.int32)
    for r in data['O0'].values():
        prompt_count[by_scene[r['scene_id']]] += 1
    for p in pairs:
        if p['a'] not in keys or p['b'] not in keys:
            raise ValueError('Pair does not belong to final-test prompts')
        pair_count[by_scene[p['scene_id']]] += 1
    if pair_count.sum() != 2298 or np.count_nonzero(pair_count) != 218:
        raise ValueError('Final-test pair scene denominator changed')

    rng = np.random.default_rng(args.seed)
    draws = rng.integers(len(scenes), size=(args.bootstrap, len(scenes)))
    sample_prompt_den = prompt_count[draws].sum(1)
    sample_pair_den = pair_count[draws].sum(1)
    if not np.all(sample_pair_den):
        raise ValueError('Empty paired bootstrap draw')
    result = {'manifest_sha256': MANIFEST_SHA, 'pairs_sha256': PAIRS_SHA,
              'bootstrap_draws': args.bootstrap, 'bootstrap_seed': args.seed,
              'prompts': len(keys), 'scenes': len(scenes), 'pairs': len(pairs),
              'pair_scenes': int(np.count_nonzero(pair_count)), 'models': {}}
    rates = {}
    for name, records in data.items():
        ps = np.zeros(len(scenes), dtype=np.int32)
        qs = np.zeros(len(scenes), dtype=np.int32)
        for r in records.values():
            ps[by_scene[r['scene_id']]] += int(r['success_25'])
        for p in pairs:
            qs[by_scene[p['scene_id']]] += int(records[p['a']]['success_25'] and
                                            records[p['b']]['success_25'])
        sampled_single = ps[draws].sum(1) / sample_prompt_den
        sampled_pair = qs[draws].sum(1) / sample_pair_den
        rates[name] = {'single': sampled_single, 'pair': sampled_pair}
        result['models'][name] = {
            'label': LABELS[name], 'prediction_file': PREDICTIONS[name],
            'single_pass': int(ps.sum()), 'single_rate': float(ps.sum() / prompt_count.sum()),
            'single_ci95': np.quantile(sampled_single, [.025, .975]).tolist(),
            'pair_pass': int(qs.sum()), 'pair_rate': float(qs.sum() / pair_count.sum()),
            'pair_ci95': np.quantile(sampled_pair, [.025, .975]).tolist(),
        }
    for name, model in result['models'].items():
        if name == 'O0':
            continue
        for metric in ('single', 'pair'):
            difference = rates[name][metric] - rates['O0'][metric]
            model[metric + '_delta_vs_O0'] = model[metric + '_rate'] - result['models']['O0'][metric + '_rate']
            model[metric + '_delta_ci95'] = np.quantile(difference, [.025, .975]).tolist()
    (out / 'comparison_metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    return result, data, pairs


def plot_rates(result, out):
    names = list(LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, metric, xlim, title in zip(
        axes, ('single', 'pair'), ((25, 67), (-2, 35)),
        ('Single-prompt Success@25', 'Strict two-prompt Success@25')):
        for yy, name in zip(y, names):
            row = result['models'][name]
            rate = 100 * row[metric + '_rate']
            lo, hi = 100 * np.asarray(row[metric + '_ci95'])
            ax.plot([lo, hi], [yy, yy], color=COLORS[name], lw=2.5, solid_capstyle='round')
            ax.scatter(rate, yy, color=COLORS[name], s=52, zorder=3,
                       edgecolor='white', linewidth=.65)
            ax.annotate(f'{rate:.2f}%', (rate, yy), xytext=(6, 0),
                        textcoords='offset points', ha='left', va='center', fontsize=8)
        ax.set_xlim(*xlim)
        ax.set_yticks(y, [LABELS[n] for n in names])
        ax.set_title(title, fontsize=11, weight='bold')
        ax.set_xlabel('Success rate (%)')
        ax.grid(axis='x', color='#D8DFE4', lw=.6)
        ax.set_axisbelow(True)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
    fig.text(.5, .01, 'Same 500 scenes; lines show 95% scene-bootstrap intervals (3,000 draws).',
             ha='center', fontsize=8, color='#4C5863')
    fig.tight_layout(rect=(0, .035, 1, 1), w_pad=1.1)
    fig.savefig(out / 'comparison_rates.pdf', bbox_inches='tight')
    fig.savefig(out / 'comparison_rates.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_deltas(result, out):
    names = [n for n in LABELS if n != 'O0']
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, metric, title, limits in zip(
        axes, ('single', 'pair'),
        ('Single-prompt difference', 'Strict-pair difference'),
        ((-20, 6), (-32, 8))):
        for yy, name in zip(y, names):
            row = result['models'][name]
            delta = 100 * row[metric + '_delta_vs_O0']
            lo, hi = 100 * np.asarray(row[metric + '_delta_ci95'])
            ax.plot([lo, hi], [yy, yy], color=COLORS[name], lw=2.5, solid_capstyle='round')
            ax.scatter(delta, yy, color=COLORS[name], s=52, zorder=3,
                       edgecolor='white', linewidth=.65)
            ax.text(.98, yy, f'{delta:+.2f} pp', transform=ax.get_yaxis_transform(),
                    ha='right', va='center', fontsize=8)
        ax.axvline(0, color='#30363B', lw=1, ls='--')
        ax.set_xlim(*limits)
        ax.set_yticks(y, [LABELS[n] for n in names])
        ax.set_title(title + ' vs selected Dense', fontsize=10.5, weight='bold')
        ax.set_xlabel('Difference in percentage points')
        ax.grid(axis='x', color='#D8DFE4', lw=.6)
        ax.set_axisbelow(True)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
    fig.text(.5, .01, 'Paired scene-bootstrap 95% intervals; models were fixed before this descriptive comparison.',
             ha='center', fontsize=8, color='#4C5863')
    fig.tight_layout(rect=(0, .035, 1, 1), w_pad=1.1)
    fig.savefig(out / 'comparison_deltas.pdf', bbox_inches='tight')
    fig.savefig(out / 'comparison_deltas.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def box_hit(feature, point):
    scale, left, top = feature['transform']
    x, y = point
    x, y = x * scale + left, y * scale + top
    x1, y1, x2, y2 = feature['box'].tolist()
    return x1 <= x <= x2 and y1 <= y <= y2


def choose_examples(pairs, predictions, features):
    categories = ('both_success', 'partial_success', 'both_fail_box_miss', 'both_fail_boxes_hit')
    chosen, seen = {}, set()
    for p in sorted(pairs, key=lambda r: (r['scene_id'], r['a'], r['b'])):
        if p['scene_id'] in seen:
            continue
        a, b = predictions[p['a']]['success_25'], predictions[p['b']]['success_25']
        if a and b:
            category = 'both_success'
        elif a or b:
            category = 'partial_success'
        else:
            fa = torch.load(features / (p['a'] + '.pt'), map_location='cpu', weights_only=True)
            fb = torch.load(features / (p['b'] + '.pt'), map_location='cpu', weights_only=True)
            category = 'both_fail_boxes_hit' if box_hit(fa, p['point_a']) and box_hit(fb, p['point_b']) else 'both_fail_box_miss'
        if category not in chosen:
            chosen[category] = p
            seen.add(p['scene_id'])
        if len(chosen) == len(categories):
            break
    if len(chosen) != len(categories):
        raise ValueError(f'Missing qualitative categories: {set(categories) - set(chosen)}')
    return [(c, chosen[c]) for c in categories]


def rotated_rectangle(ax, grasp, color, linewidth):
    x, y, width, height, theta = map(float, grasp)
    cosine, sine = math.cos(theta), math.sin(theta)
    corners = [(x + dx * cosine - dy * sine, y + dx * sine + dy * cosine)
               for dx, dy in ((-width/2, -height/2), (width/2, -height/2),
                              (width/2, height/2), (-width/2, height/2))]
    ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=color, linewidth=linewidth))


def plot_qualitative(args, out, data, pairs):
    features = Path(args.features)
    selected = choose_examples(pairs, data['O0'], features)
    ds = GraspDataset(args.root, args.manifest, 'test')
    index = {r['key']: i for i, r in enumerate(ds.rows)}
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = PaGGraspHeads(ck['z_dim']).to(args.device).eval()
    model.load_state_dict(ck['model'])
    fig, axes = plt.subplots(4, 4, figsize=(12.8, 11.8))
    case_index = []
    with torch.inference_mode():
        for row, (category, pair) in enumerate(selected):
            maps = []
            items = []
            patch = torch.load(features / (pair['scene_id'] + '.dino.pt'),
                               map_location='cpu', weights_only=True).float()[None].to(args.device)
            for key in (pair['a'], pair['b']):
                sample = ds[index[key]]
                feat = torch.load(features / (key + '.pt'), map_location='cpu', weights_only=True)
                pred = model(patch, feat['z'].float()[None].to(args.device),
                             feat['box'].float()[None].to(args.device))
                maps.append(pred['target_score'][0, 0].cpu().numpy())
                items.append((key, sample, feat))
            vmax = max(float(m.max()) for m in maps)
            details = {'category': category, 'scene_id': pair['scene_id'], 'a': pair['a'], 'b': pair['b'],
                       'success_a': bool(data['O0'][pair['a']]['success_25']),
                       'success_b': bool(data['O0'][pair['b']]['success_25']),
                       'mask_iou': pair['mask_iou']}
            for side, ((key, sample, feat), score) in enumerate(zip(items, maps)):
                details[f'prompt_{"a" if side == 0 else "b"}'] = sample['prompt']
                image = np.asarray(sample['image'])
                h, w = image.shape[:2]
                ax, heat = axes[row, side*2:side*2+2]
                ax.imshow(image)
                ax.imshow(np.ma.masked_where(sample['mask'] == 0, sample['mask']),
                          cmap='Greens', alpha=.16, vmin=0, vmax=1)
                for gt in sample['grasp'][:3, 1:].tolist():
                    rotated_rectangle(ax, [*gt[:4], math.radians(gt[4])], '#58D958', 1.3)
                prediction = data['O0'][key]['prediction']
                rotated_rectangle(ax, prediction, '#E83232', 1.8)
                scale, left, top = feat['transform']
                x1, y1, x2, y2 = feat['box'].tolist()
                if x1 >= 0 and x2 > x1 and y2 > y1:
                    ax.add_patch(Rectangle(((x1-left)/scale, (y1-top)/scale),
                                           (x2-x1)/scale, (y2-y1)/scale,
                                           fill=False, edgecolor='#2AC7E5', linewidth=1.4))
                status = 'PASS' if data['O0'][key]['success_25'] else 'FAIL'
                prompt_title = textwrap.fill(f'{side + 1}. {sample["prompt"]}', width=34)
                ax.set_title(f'{prompt_title}\n{status}: RGB / GT / prediction / box', fontsize=8)
                heat.imshow(score, cmap='magma', extent=(0, w, h, 0), vmin=0, vmax=vmax)
                heat.scatter([prediction[0]], [prediction[1]], c='red', marker='x', s=35)
                heat.scatter([g[1] for g in sample['grasp'][:3]],
                             [g[2] for g in sample['grasp'][:3]], c='#58D958', marker='+', s=35)
                heat.set_title('Fused score; + GT center, × prediction', fontsize=8.5)
                for axis in (ax, heat):
                    axis.set_xticks([]); axis.set_yticks([])
                details[f'box_hit_{side + 1}'] = box_hit(feat, pair['point_a' if side == 0 else 'point_b'])
            axes[row, 0].set_ylabel(category.replace('_', ' '), fontsize=9, fontweight='bold')
            case_index.append(details)
    fig.suptitle('Selected Dense on four deterministic strict-pair examples (illustrative)', fontsize=13)
    fig.text(.5, .012, 'Green = valid GT / part mask; red = selected grasp; cyan = first Florence box. Each row is one scene.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .97), h_pad=1.4)
    fig.savefig(out / 'qualitative_pairs.pdf', bbox_inches='tight')
    fig.savefig(out / 'qualitative_pairs.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    (out / 'case_index.json').write_text(json.dumps(case_index, indent=2) + '\n')


def run(args):
    validate_files(args)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result, data, pairs = summarize(args, out)
    plot_rates(result, out)
    plot_deltas(result, out)
    plot_qualitative(args, out, data, pairs)
    print(json.dumps({name: {'single': r['single_rate'], 'pair': r['pair_rate']}
                      for name, r in result['models'].items()}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/fyh/data')
    p.add_argument('--manifest', default='splits/dense_depth_final_manifest.jsonl')
    p.add_argument('--pairs', default='splits/dense_depth_final_pairs.jsonl')
    p.add_argument('--features', default='runs/dense_depth_final_features')
    p.add_argument('--checkpoint', default='reports/backups/o0_best_original.pt')
    p.add_argument('--output', default='docs/logs/figures')
    p.add_argument('--bootstrap', type=int, default=3000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())
