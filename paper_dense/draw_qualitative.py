"""Render two fixed, illustrative final-test prompt pairs for the short paper."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import torch

from pag_grasp.data import GraspDataset


def draw_grasp(ax, grasp, color, width):
    x, y, w, h, theta = map(float, grasp)
    cosine, sine = math.cos(theta), math.sin(theta)
    vertices = [(x + dx*cosine - dy*sine, y + dx*sine + dy*cosine)
                for dx, dy in ((-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2))]
    ax.add_patch(Polygon(vertices, closed=True, fill=False, edgecolor=color, lw=width))


def run(args):
    cases = json.loads(Path(args.case_index).read_text())
    cases = [next(c for c in cases if c['category'] == category)
             for category in ('both_success', 'both_fail_box_miss')]
    predictions = {r['key']: r for r in map(json.loads, Path(args.predictions).read_text().splitlines())}
    ds = GraspDataset(args.root, args.manifest, 'test')
    index = {r['key']: i for i, r in enumerate(ds.rows)}
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.05))
    short_titles = {
        ('both_success', 'a'): 'Pencil body',
        ('both_success', 'b'): 'Apple skin',
        ('both_fail_box_miss', 'a'): 'Headphone earpieces',
        ('both_fail_box_miss', 'b'): 'Key material',
    }
    for row, case in enumerate(cases):
        for col, side in enumerate(('a', 'b')):
            key = case[side]
            sample = ds[index[key]]
            feature = torch.load(Path(args.features) / (key + '.pt'),
                                 map_location='cpu', weights_only=True)
            ax = axes[row, col]
            ax.imshow(np.asarray(sample['image']))
            for gt in sample['grasp'][:3, 1:].tolist():
                draw_grasp(ax, [*gt[:4], math.radians(gt[4])], '#4BE04B', 1.05)
            draw_grasp(ax, predictions[key]['prediction'], '#E83030', 1.45)
            scale, left, top = feature['transform']
            x1, y1, x2, y2 = feature['box'].tolist()
            if x1 >= 0 and x2 > x1 and y2 > y1:
                ax.add_patch(Rectangle(((x1-left)/scale, (y1-top)/scale),
                                       (x2-x1)/scale, (y2-y1)/scale,
                                       fill=False, edgecolor='#1DC5E7', lw=1.1))
            outcome = 'correct' if predictions[key]['success_25'] else 'wrong'
            ax.set_title(f'{short_titles[(case["category"], side)]}\n{outcome}',
                         fontsize=6.9, pad=1.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.text(.01, .735, 'Both pass', rotation=90, va='center', ha='left', fontsize=7.3)
    fig.text(.01, .27, 'Both fail', rotation=90, va='center', ha='left', fontsize=7.3)
    fig.subplots_adjust(left=.105, right=.99, top=.97, bottom=.015, wspace=.035, hspace=.22)
    fig.savefig(args.output + '.pdf', bbox_inches='tight')
    fig.savefig(args.output + '.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/fyh/data')
    p.add_argument('--manifest', default='splits/dense_depth_final_manifest.jsonl')
    p.add_argument('--features', default='runs/dense_depth_final_features')
    p.add_argument('--predictions', default='reports/dense_final_original.jsonl')
    p.add_argument('--case-index', default='docs/logs/figures/case_index.json')
    p.add_argument('--output', default='paper_dense/qualitative_pairs')
    run(p.parse_args())
