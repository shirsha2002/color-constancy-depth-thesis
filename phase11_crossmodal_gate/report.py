"""Report every condition and declared contrast, including negative outcomes."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shared import *


def main():
    verify=json.loads((HOME/'independent_verification.json').read_text());assert verify['status']=='PASS'
    summary=json.loads((HOME/'summary.json').read_text());pairs=json.loads((HOME/'paired.json').read_text())
    response=json.loads((HOME/'gate_response.json').read_text())
    labels={'geometry':'Geometry only','global_rgb':'Global RGB cues','local_rgb':'Local RGB cues'}
    styles={'geometry':(':','^'),'global_rgb':('--','s'),'local_rgb':('-','o')}
    folder=HOME/'figures';folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for mode in labels:
        chosen=[r for r in summary if r['method']==mode and r['selection']=='fixed_final']
        y=[next(r['mean'] for r in chosen if r['condition']==c) for c in DAMAGE]
        line,marker=styles[mode]
        axes[0].plot(range(5),y,color='black',linestyle=line,marker=marker,label=labels[mode])
    axes[0].set_xticks(range(5),['Clean','Noise .1','Noise .3','Drop half','Shuffle'])
    axes[0].set_ylabel('Mean test angular error (degrees)');axes[0].set_title('All fixed-final conditions, 100 epochs')
    axes[0].legend(fontsize=9);axes[0].set_ylim(bottom=0)
    for index,p in enumerate(pairs):
        lo,hi=p['conditional95'];axes[1].errorbar(p['mean_deg'],index,
            xerr=[[p['mean_deg']-lo],[hi-p['mean_deg']]],fmt='o',color='black',capsize=3)
    axes[1].axvline(0,color='black',ls='--')
    short=[]
    for p in pairs:
        name=p['contrast'].replace('local_rgb','Local').replace('global_rgb','Global').replace('geometry','Geometry')
        short.append(name+' / '+('clean' if p['endpoint']=='clean' else 'damaged mean'))
    axes[1].set_yticks(range(6),short);axes[1].invert_yaxis()
    axes[1].set_xlabel('Error difference, conditional 95% interval')
    axes[1].set_title('All declared contrasts, unadjusted')
    fig.tight_layout();fig.savefig(folder/'all_conditions_and_contrasts.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for fold in range(3):
        for mode in labels:
            history=json.loads((HOME/'runs'/mode/f'fold{fold}/history.json').read_text())
            line,_=styles[mode]
            axes[fold].plot([r['epoch'] for r in history],[r['validation_mean_deg'] for r in history],color='black',ls=line,lw=1,label=labels[mode])
        axes[fold].set_title(f'Fold {fold}: inner validation');axes[fold].set_xlabel('Epoch');axes[fold].set_ylim(bottom=0)
    axes[0].set_ylabel('Angular error (degrees)');axes[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(folder/'validation_curves.png',dpi=180);plt.close(fig)
    lines=['# Cross-modal cue mechanism pilot results','',
        'Nine new local Intel-GPU models, 100 epochs, three official ETH3D folds, one seed per fold. Development evidence on previously inspected captures; no independent scene or novelty claim.',
        '', '## Fixed-final held-out results', '',
        'Mean recovery angular error in degrees, lower is better. All three methods share the new seed rule and training protocol. The older 0.98-degree PCCC run and phase-ten results use different seeds/budgets and are not this pilot\'s matched controls.', '',
        '| Gate | Clean | Noise .1 | Noise .3 | Drop half | Shuffle |','|---|---:|---:|---:|---:|---:|']
    for mode in labels:
        chosen={r['condition']:r for r in summary if r['method']==mode and r['selection']=='fixed_final'}
        lines.append('| '+labels[mode]+' | '+' | '.join(f'{chosen[c]["mean"]:.4f}' for c in DAMAGE)+' |')
    lines+=['','## All declared fixed-final comparisons','','Negative favors the first method. Primary endpoints compare local versus global RGB cues. All intervals are unadjusted conditional capture-bootstrap intervals and do not cover repeated-seed or independent-room uncertainty.', '',
        '| Contrast | Role | Endpoint | Mean difference | Conditional 95% interval |','|---|---|---|---:|---|']
    for p in pairs:lines.append(f"| {p['contrast']} | {p['role']} | {p['endpoint']} | {p['mean_deg']:+.4f} | [{p['conditional95'][0]:+.4f}, {p['conditional95'][1]:+.4f}] |")
    primary=[p for p in pairs if p['role']=='primary']
    conclusion='Both primary intervals include zero; local RGB cues have no established advantage over scene-level RGB context in this pilot.' if all(p['conditional95'][0]<=0<=p['conditional95'][1] for p in primary) else 'At least one primary conditional interval excludes zero. Report both endpoints and their directions; this is descriptive development evidence, not independent confirmation.'
    lines+=['',conclusion,'','## Mechanism and limitations','',
        'The six-input RGB gates have equal active capacity (34,052 parameters), identical initialization and matching data/damage RNG streams. Geometry-only has 34,020 parameters. Extra RGB statistics describe local appearance variation, not measured reliability; reflectance boundaries can also change them.',
        '', '| Gate | Fold | Mean gate response to XYZ-only shuffle on validation |','|---|---:|---:|']
    for r in response:lines.append(f"| {r['mode']} | {r['fold']} | {r['mean_gate_response']:.6g} |")
    lines+=['','A response to shuffled correspondence does not demonstrate correct quality estimation or better illuminant recovery. No target illuminants or corruption identifiers enter the forward call. Synthetic depth damage on real captures is not a rendered-scene or real-sensor failure study.',
        '', '## Supplementary numerical sensitivity', '',
        'A post-hoc CPU diagnostic used the first 16 training captures of each fold, with no outer-test scoring or model selection. Doubling RGB left the new normalized appearance cues unchanged in those batches. Coordinate scaling by two or one-half changed one validity decision in each of the fold-0 and fold-1 batches, and none in fold 2; the largest cue change among points remaining valid was 0.03359. These batches can overlap and are not independent samples. The absolute depth-validity threshold can change membership under scaling. This candidate therefore has no demonstrated general coordinate-scale invariance. See numerical_checks.json; the frozen model was not changed after these checks.',
        '', '## Verification and evidence', '',
        'Independent audit passed: all 18 checkpoint states loaded, validation selection/histories checked, 1170 clean test predictions reproduced exactly, and 5850 test-error values independently recomputed. Historical sources and numerical results are unchanged. No cloud or external server was used.',
        '', 'All checkpoint-selection results, per-fold outcomes and worst-quarter errors are retained in summary.json and per_fold.json. Repeated seeds, longer matched schedules, broader literature assessment and genuinely independent scenes remain outstanding. This module outputs illumination, not a depth map.',
        '', 'The mechanism builds on an existing multimodal research direction, not a novelty claim. See [primary-source context](LITERATURE.md) and the [frozen protocol](PROTOCOL.md).',
        '', '![All conditions and all comparisons](figures/all_conditions_and_contrasts.png)', '',
        '![Every fold validation curve](figures/validation_curves.png)','']
    (HOME/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    print(conclusion,flush=True)
    print('Written complete result tables and grayscale figures.',flush=True)


if __name__=='__main__':main()
