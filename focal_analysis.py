"""Paired BCE/focal CV effects, with explicit class-support denominators."""
import csv
import json
import math
from pathlib import Path
import statistics

from annotation_cycle import CLASSES, atomic_text
from cross_validation import class_coverage


def paired_statistics(pairs):
    if not pairs:
        return {'n_pairs':0,'bce_mean':None,'focal_mean':None,'delta_mean':None,'delta_std':None}
    if not all(math.isfinite(value) for pair in pairs for value in pair):
        raise ValueError('Nonfinite paired focal metric')
    baseline, focal = zip(*pairs)
    deltas = [second-first for first,second in pairs]
    return {'n_pairs':len(pairs),'bce_mean':statistics.mean(baseline),
            'focal_mean':statistics.mean(focal),'delta_mean':statistics.mean(deltas),
            'delta_std':statistics.stdev(deltas) if len(pairs)>1 else None}


def validate_pair(pair):
    first,second = pair['bce'],pair['focal']
    if (first['seed'] != second['seed'] or first['seed'] != pair['seed'] or
            any(arm.get('run') != pair['run'] for arm in (first,second))):
        raise ValueError('BCE/focal run identities or seeds differ')
    ignored = {'project','name','save_dir'}
    for arm,name in ((first,'bce'),(second,'focal')):
        if arm['training']['classification_loss']['name'] != name:
            raise ValueError('BCE/focal training report has the wrong classification objective')
        training_support = arm['training'].get('training_class_support')
        if (not isinstance(training_support,list) or len(training_support)!=len(CLASSES) or
                any(not isinstance(value,int) or value<0 for value in training_support)):
            raise ValueError('Paired comparison requires seven explicit training class counts')
        for split in ('val','test'):
            rows = arm[split].get('per_class_metrics',[])
            if (len(rows)!=len(CLASSES) or {row['class_id'] for row in rows} != set(range(len(CLASSES))) or
                    any(not isinstance(row.get('labelled_instances'),int) or row['labelled_instances']<0 for row in rows)):
                raise ValueError('Paired comparison requires explicit evaluation class counts')
            if arm[split]['checkpoint_sha256'] != arm['training']['checkpoint_sha256']:
                raise ValueError('Evaluation does not match its trained checkpoint')
            if arm[split]['eval_split'] != split:
                raise ValueError('Wrong evaluation split in paired comparison')
    for stage in ('training','val','test'):
        a,b = first[stage],second[stage]
        if a['dataset_manifest_sha256'] != b['dataset_manifest_sha256']:
            raise ValueError('BCE/focal datasets differ')
        omit = ignored | ({'model'} if stage != 'training' else set())
        if ({key:value for key,value in a['effective_arguments'].items() if key not in omit} !=
                {key:value for key,value in b['effective_arguments'].items() if key not in omit}):
            raise ValueError('BCE/focal effective protocols differ')
        if a['versions'] != b['versions']:
            raise ValueError('BCE/focal software versions differ')
    for key in ('initial_checkpoint_sha256','feature_dropout','mask_loss','training_class_support'):
        if first['training'].get(key) != second['training'].get(key):
            raise ValueError('BCE/focal training provenance differs: '+key)
    if first['training']['convergence']['settings'] != second['training']['convergence']['settings']:
        raise ValueError('BCE/focal convergence policies differ')


def summarize_comparison(pairs, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if len(pairs)<2 or len({pair['run'] for pair in pairs}) != len(pairs):
        raise ValueError('Require at least two distinct matched CV runs')
    for pair in pairs:
        validate_pair(pair)
    objectives = {name:pairs[0][name]['training']['classification_loss'] for name in ('bce','focal')}
    if any(pair[name]['training']['classification_loss'] != objectives[name] for pair in pairs for name in objectives):
        raise ValueError('Classification settings changed between CV runs')
    coverage = {}
    for name in ('bce','focal'):
        coverage[name] = {(row['run'],row['split'],row['class_id']):row
                          for row in class_coverage([pair[name] for pair in pairs])}
    if set(coverage['bce']) != set(coverage['focal']):
        raise ValueError('BCE/focal fold coverage differs')
    for key,a in coverage['bce'].items():
        b=coverage['focal'][key]
        if any(a[field] != b[field] for field in ('training_instances','evaluation_instances','evaluable')):
            raise ValueError('BCE/focal class support differs')
    aggregate=[]
    per_class=[]
    for split in ('val','test'):
        keys=sorted(key for key in pairs[0]['bce'][split]['metrics'] if key.startswith('metrics/'))
        for key in keys:
            values=[(float(pair['bce'][split]['metrics'][key]),float(pair['focal'][split]['metrics'][key])) for pair in pairs]
            aggregate.append(dict(split=split,metric=key,**paired_statistics(values)))
        for class_id,name in enumerate(CLASSES):
            all_rows=[(coverage['bce'][(pair['run'],split,class_id)],coverage['focal'][(pair['run'],split,class_id)]) for pair in pairs]
            for stratum in ('all','seen_in_training','unseen_in_training'):
                selected=[(a,b) for a,b in all_rows if a['evaluable'] and (stratum=='all' or a['status']==stratum)]
                for domain in ('box','mask'):
                    for metric in ('precision','recall','mAP50','mAP50_95'):
                        values=[(float(a[domain][metric]),float(b[domain][metric])) for a,b in selected
                                if a[domain] is not None and b[domain] is not None]
                        per_class.append(dict(split=split,class_id=class_id,**{'class':name},
                            stratum=stratum,metric=domain+'/'+metric,
                            missing_evaluation_runs=sum(not a['evaluable'] for a,_ in all_rows),
                            unseen_training_evaluable_runs=sum(a['evaluable'] and a['training_instances']==0 for a,_ in all_rows),
                            **paired_statistics(values)))
    output=Path(output)
    result={'analysis':'matched-seed BCE versus focal grouped CV','metrics':aggregate,'per_class':per_class,
            'classification_losses':objectives,
            'class_coverage':{name:list(rows.values()) for name,rows in coverage.items()},'runs':pairs,
            'all_converged':all(pair[name]['training']['convergence']['converged'] for pair in pairs for name in ('bce','focal')),
            'error_bars':'sample SD of paired focal-minus-BCE differences, not confidence intervals'}
    atomic_text(output/'summary.json',json.dumps(result,indent=2)+'\n')
    for filename,rows in (('metrics.csv',aggregate),('per_class_effects.csv',per_class)):
        with (output/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    figure,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for index,split in enumerate(('val','test')):
        for column,metric in enumerate(('mask/mAP50_95','mask/recall')):
            ax=axes[index,column]
            for row in per_class:
                if row['split']==split and row['metric']==metric and row['stratum']=='all' and row['n_pairs']:
                    ax.errorbar(row['class_id'],row['delta_mean'],yerr=row['delta_std'],fmt='o',capsize=4,color='C0')
                    ax.annotate('n='+str(row['n_pairs']),(row['class_id'],row['delta_mean']),xytext=(4,5),textcoords='offset points')
            ax.axhline(0,color='grey',linewidth=1);ax.set_xticks(range(7),CLASSES)
            ax.set_title(split+': '+metric);ax.set_ylabel('Focal − BCE, mean ± sample SD')
    figure.savefig(output/'focal_effect.png',dpi=160);plt.close(figure)
    text='# Paired focal-loss cross-validation\n\nIdentical acquisition splits, seeds and pretrained initialization in both arms.\n\n'
    text+=f"Focal gamma: {objectives['focal']['gamma']}; alpha: `{objectives['focal']['alpha']}`.\n\n"
    text+=result['error_bars']+'. Missing evaluation classes are excluded pairwise, never replaced with zero.\n\n'
    text+=f"All runs converged: {result['all_converged']}. Capped runs are not converged. Raw BCE/focal loss magnitudes are not directly comparable.\n\n"
    text+='| Split | Class | Metric | Pairs | Focal − BCE | SD | Missing evaluation runs | Evaluated but unseen in training |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n'
    for row in per_class:
        if row['stratum']=='all' and row['metric'] in ('mask/mAP50_95','mask/recall'):
            mean='NA' if row['delta_mean'] is None else f"{row['delta_mean']:+.6f}"
            std='NA' if row['delta_std'] is None else f"{row['delta_std']:.6f}"
            text+=f"| {row['split']} | {row['class']} | {row['metric']} | {row['n_pairs']} | {mean} | {std} | {row['missing_evaluation_runs']} | {row['unseen_training_evaluable_runs']} |\n"
    text+='\n![Paired effects](focal_effect.png)\n\nSee `per_class_effects.csv` for separate seen/unseen-training strata and all box/mask metrics. '
    text+='Each arm has `class_support.csv`, metrics and plots under `bce/` or `focal/`. '
    text+='Use validation to select gamma/alpha; repeated frozen-test measurements are not a tuning set or independent biological replicates.\n'
    atomic_text(output/'report.md',text)
    return result
