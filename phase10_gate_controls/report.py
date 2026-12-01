"""Render all declared contrasts and validation feasibility evidence in black."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import HOME, P9, write, sha


def main():
    audit=json.loads((HOME/'independent_verification.json').read_text());assert audit['status']=='PASS'
    diagnostic=json.loads((HOME/'diagnostics.json').read_text())
    feasibility=json.loads((HOME/'longer_feasibility.json').read_text())
    summary=json.loads((HOME/'summary.json').read_text())
    pairs=json.loads((HOME/'paired.json').read_text())
    correspondence=json.loads((HOME/'correspondence_check.json').read_text());assert correspondence['status']=='PASS'
    old=json.loads((P9/'pilot_v1/summary.json').read_text())
    history=json.loads((HOME/'runs/learned_1000/fold0/history.json').read_text())
    figure=HOME/'figures';figure.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black'})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for fold,marker in enumerate(('o','s','^')):
        rows=[r for r in diagnostic['gate_rows'] if r['subset']=='validation' and r['fold']==fold]
        med=np.array([r['valid_point_gate']['quantiles'][3] for r in rows])
        low=np.array([r['valid_point_gate']['quantiles'][2] for r in rows]);high=np.array([r['valid_point_gate']['quantiles'][4] for r in rows])
        axes[0].errorbar(np.arange(5)+(fold-1)*.08,med,yerr=[med-low,high-med],color='black',marker=marker,
                         linestyle=('-','--',':')[fold],label=f'Fold {fold}',capsize=3)
    axes[0].set_xticks(range(5),['Clean','Noise .1','Noise .3','Drop half','Shuffle'])
    axes[0].set_ylim(0,1);axes[0].set_ylabel('Valid-point gate median and IQR')
    axes[0].set_title('Historical learned gate on inner validation');axes[0].legend()
    v=np.array([r['validation_mean_deg'] for r in history]);epochs=np.arange(1,len(v)+1)
    axes[1].plot(epochs,v,color='.7',lw=.7,label='Raw validation')
    axes[1].plot(epochs[19:],np.convolve(v,np.ones(20)/20,mode='valid'),color='black',label='20-epoch rolling mean')
    axes[1].axvline(100,color='black',ls='--',lw=1,label='Historical 100-epoch budget')
    axes[1].set_xlabel('Epoch');axes[1].set_ylabel('Validation angular error (degrees)')
    axes[1].set_ylim(bottom=0);axes[1].set_title('Longer run: fold 0 validation only');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(figure/'gate_and_validation.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.6))
    for i,p in enumerate(pairs):
        lo,hi=p['conditional95'];ax.errorbar(p['mean_deg'],i,xerr=[[p['mean_deg']-lo],[hi-p['mean_deg']]],fmt='o',color='black',capsize=4)
    ax.axvline(0,color='black',ls='--');ax.set_yticks(range(4),[p['contrast']+' / '+p['endpoint'] for p in pairs])
    ax.set_xlabel('Angular-error difference (degrees), conditional 95% interval')
    ax.set_title('All predeclared descriptive control contrasts');ax.invert_yaxis()
    fig.tight_layout();fig.savefig(figure/'control_contrasts.png',dpi=180);plt.close(fig)
    lookup={(r['method'],r['condition']):r['mean'] for r in old+summary if r['selection']=='fixed_final'}
    lines=['# Gate control extension and longer-run feasibility','',
        'Completed local Intel-GPU development experiment, 1 December 2026. No Modal or external server job was launched.',
        '', 'Three new scalar constant-gate controls completed 100 epochs across the official ETH3D folds. One learned-gate fold completed 1000 epochs for training/validation feasibility only. Historical pilot sources and results are unchanged.',
        '', '## Fixed-final held-out results', '',
        'Mean recovery angular error in degrees; lower is better. All rows below use the 100-epoch protocol. The 1000-epoch model is excluded from this table.', '',
        '| Method | Clean | Noise .1 | Noise .3 | Drop half | Shuffle |','|---|---:|---:|---:|---:|---:|']
    for name in ('rgb','ordinary','mask','constant','learned','learned_clean','learned_no_consistency','pccc'):
        lines.append('| '+name+' | '+' | '.join(f'{lookup[name,c]:.4f}' for c in ('clean','noise10','noise30','drop50','shuffle'))+' |')
    lines+=['','## All declared comparisons','','Negative favors the first method. Intervals are unadjusted paired capture-bootstrap intervals, conditional on these trained models and previously inspected captures. They do not establish seed or scene generalization.',
        '', '| Contrast | Endpoint | Mean difference | Conditional 95% interval |','|---|---|---:|---|']
    for p in pairs:lines.append(f"| {p['contrast']} | {p['endpoint']} | {p['mean_deg']:+.4f} | [{p['conditional95'][0]:+.4f}, {p['conditional95'][1]:+.4f}] |")
    lines+=['','## Gate behavior','','Only training and inner-validation captures were used for this diagnosis. Missing points are excluded from the valid-point statistics.', '',
        '| Fold | Clean validation gate mean | Standard deviation | Gate/disagreement correlation |','|---|---:|---:|---:|']
    for r in diagnostic['gate_rows']:
        if r['subset']=='validation' and r['condition']=='clean':
            lines.append(f"| {r['fold']} | {r['valid_point_gate']['mean']:.4f} | {r['valid_point_gate']['std']:.4f} | {r['gate_disagreement_pearson']:+.4f} |")
    lines+=['','The gate is not globally saturated at zero or one. Its association with depth disagreement changes sign across folds. Neither association nor mixing weight is calibrated depth reliability; real depth edges can also cause disagreement.',
        '', 'A supplementary post-hoc training-only check held RGB fixed while permuting XYZ. In all three folds, gate weights followed that permutation within 1.2e-7. Because the gate receives geometry-only cues, its gate distribution cannot independently reveal incorrect RGB/XYZ correspondence. This does not imply that the full fused prediction is invariant. See correspondence_check.json; no held-out scores were used in this check.',
        '', 'All four declared intervals include zero. The study establishes neither an input-gating benefit over the scalar control nor statistical equivalence between methods.',
        '', 'The scalar control has 33,924 active parameters versus 34,020 for the learned gate. Shared branches/head start identically. A positive constant can also be absorbed into geometry-branch scaling, so this is an optimization/control diagnostic rather than a new expressive architecture.',
        '', '## Longer training feasibility without test scoring', '',
        f"Fold 0 has 26 inner-validation captures. Epoch 100 validation: {feasibility['epoch100_validation_deg']:.4f} degrees. Epoch 1000 validation: {feasibility['epoch1000_validation_deg']:.4f} degrees. Best validation: {feasibility['best_validation_deg']:.4f} at epoch {feasibility['best_validation_epoch']}.",
        '', 'The first 100 epochs reproduce the old learned fold-0 weights and training losses exactly. No new held-out prediction or test accuracy was produced for the 1000-epoch model. Validation-based feasibility cannot demonstrate generalization or be compared with held-out scores.',
        '', '## Verification and next milestone', '',
        'Independent audit passed: nine checkpoint states loaded and re-inferred on validation, 390 clean constant-control test predictions reproduced exactly, and all 1950 new test angles independently recomputed. Original source hashes remain unchanged.',
        '', 'Next, define a matched longer-schedule comparison across gate, mask, ordinary and constant controls, with repeated seeds and a frozen selection rule. Estimate local/cloud runtime before execution. Independent scenes and genuine rendered-scene experiments remain outstanding. The current output is illumination, not a depth map; formal thesis-scope alignment remains a supervisor decision.',
        '', '![Gate diagnosis and validation-only learning curve](figures/gate_and_validation.png)', '',
        '![All declared control contrasts](figures/control_contrasts.png)', '']
    (HOME/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    print('Written RESULTS.md and two grayscale evidence figures.',flush=True)


if __name__=='__main__':main()
