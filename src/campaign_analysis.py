"""Section 3 case study: notebook-only results, no persisted models or caches."""
import sys
sys.dont_write_bytecode = True
from campaign_presentation import heading, paragraph, show_table, show_figure
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.calibration import calibration_curve
from campaign_modeling import *


def feature_availability(data, membership, reference_date):
    rows=[]
    for column in list(data.columns)+['Cluster','Persona']:
        used=column in MODEL_FEATURES
        availability='Conditional: a pre-contact snapshot is required'
        action='Exclude from primary model'
        if column=='Response':
            availability='Outcome of the modeled pilot; next-campaign outcome is unknown'
            action='Confirmed target leakage if used as input; label only'
        elif column=='ID':
            availability='Known identifier'
            action='Join and integrity checks only; never a predictor'
        elif column in HISTORY:
            availability='Potential prior-campaign history; chronological order is not documented'
            action='Exclude conservatively; sensitivity analysis only if genuinely prior'
        elif column in ['Z_CostContact','Z_Revenue']:
            availability='Known campaign economics'
            action='Use in profit calculations; exclude constant predictors'
        elif column in ['Age','Year_Birth','Age_Bin','Marital_Status']:
            availability='Known if collected lawfully; Age uses the fixed historical reference year'
            action='Exclude age/marital attributes and duplicates to reduce sensitive targeting'
        elif column=='Education':
            availability='Known survey attribute, assumed recorded before contact'
            action='Use as nominal category; consent and proxy-discrimination review required'
        elif column=='Income':
            availability='Known survey income if collected before contact'
            action='Use; restore flagged imputations to missing and learn median inside folds'
        elif column=='Income_Imputed':
            availability='Known data-quality flag, independent of Response'
            action='Restore missing income; fold-fitted imputer adds an indicator'
        elif column in ['IncomeBand','Income_Bin']:
            availability='Income-derived bins available with the same survey snapshot'
            action='Exclude duplicate income encoding and globally imputed derivative'
        elif column=='Dt_Customer':
            availability='Known historical enrollment date'
            action='Exclude raw date; use fixed-reference tenure instead'
        elif column=='Customer_Tenure_Days':
            availability=f'Enrollment-derived at fixed {reference_date:%Y-%m-%d} reference; no Response used'
            action='Use; do not recompute relative to today during this experiment'
        elif column in ['Kidhome','Teenhome']:
            availability='Known household information if current and consented'
            action='Exclude component duplicates; use TotalChildren'
        elif column=='TotalChildren':
            availability='Row sum of Kidhome and Teenhome; no Response used'
            action='Use count; still personal information and a possible demographic proxy'
        elif column=='TotalSpending':
            availability='Row sum of six product-spending fields, conditional on their cutoff'
            action='Exclude exact aggregate duplication; six component categories are used'
        elif column=='TotalPurchases':
            availability='Row sum of web/catalog/store purchases at the pre-contact cutoff'
            action='Use; excludes deals because deals are a subset of channel purchases'
        elif column in ['NumWebPurchases','NumStorePurchases']:
            action='Exclude channel duplicates; total purchases and catalog intensity are used'
        elif column in ['Cluster','Persona']:
            availability='Section 2 unsupervised segmentation; constructed without campaign outcomes'
            action='Segment-policy analysis only; exclude global cluster construction from supervised model inputs'
        elif used:
            action='Use only if measured before the campaign being predicted'
        rows.append({'Feature':column,'Availability before contact':availability,'Primary model':used,'Treatment':action})
    return pd.DataFrame(rows)


def pilot_summary(response, label):
    n=len(response); successes=int(np.sum(response));low,high=wilson_interval(successes,n)
    return {'Population':label,'Customers':n,'Responders':successes,'Response rate':successes/n,
        'Wilson low':low,'Wilson high':high,'Cost MU':COST*n,'Revenue MU':REVENUE*successes,
        'Profit MU':REVENUE*successes-COST*n}


def run_case_study():
    payload={'blocks':[]}
    environment=verified_environment()
    heading(payload,'Analysis environment')
    show_table(payload,environment,'Installed and reference package versions. See requirements-python.txt for the full set of pins.')
    paragraph(payload,f'Python used for this run is {sys.version.split()[0]}. The reference version is 3.10.12. '
        'A package mismatch produces a warning and the analysis continues. Cross-validation splits and '
        'model estimates can differ by version. Use the pinned environment to reproduce the reported figures.')
    data = pd.read_csv(ROOT / 'data/processed/customers-cleaned.csv')
    membership = pd.read_csv(ROOT / 'data/processed/customer-segments.csv')
    assert data.ID.is_unique and membership.ID.is_unique
    assert set(data.ID)==set(membership.ID)
    membership=membership.set_index('ID').loc[data.ID].reset_index()
    assert len(data)==len(membership) and not data.isna().any().any()
    assert set(data.Response.unique())=={0,1}
    assert data.Z_CostContact.nunique()==data.Z_Revenue.nunique()==1
    assert data.Z_CostContact.iloc[0]==COST and data.Z_Revenue.iloc[0]==REVENUE
    y=data.Response.to_numpy(int);clusters=membership.Cluster.to_numpy()
    raw = pd.read_csv(ROOT / 'data/raw/retail-marketing.csv', sep='\t')
    reference_date=pd.to_datetime(raw.Dt_Customer,format='%d-%m-%Y').max()
    enrollment=pd.to_datetime(data.Dt_Customer,format='%Y-%m-%d')
    assert np.array_equal(data.Age.to_numpy(),reference_date.year-data.Year_Birth.to_numpy())
    assert np.array_equal(data.Customer_Tenure_Days.to_numpy(),(reference_date-enrollment).dt.days.to_numpy())
    assert set(data.ID).issubset(set(raw.ID))
    assert np.array_equal(raw.set_index('ID').loc[data.ID,'Response'].to_numpy(),y)
    excluded=raw.loc[~raw.ID.isin(data.ID)]
    heading(payload,'a. Diagnosing the pilot')
    pilot=pd.DataFrame([pilot_summary(raw.Response.to_numpy(),'Original pilot'),pilot_summary(y,'Cleaned analysis cohort')])
    show_table(payload,pilot[['Population','Customers','Responders','Response rate','Wilson low','Wilson high']],
        'Observed response rates and two-sided 95% Wilson intervals, with original and cleaned populations distinguished.')
    show_table(payload,pilot[['Population','Cost MU','Revenue MU','Profit MU']],
        'Pilot economics: every contact costs 3 MU; each recorded acceptance produces 11 MU of revenue.')
    paragraph(payload,f'Expected profit per contact is 11p - 3 MU. Contacting a customer is profitable '
        f'under the stated accounting model when p > p* = 3/11 = {BREAK_EVEN:.4%}. '
        f'The cleaned-cohort response rate {y.mean():.4%} is below this threshold, so contacting '
        f'all {len(y)} gives {REVENUE*y.sum()-COST*len(y):,.0f} MU. The actual original pilot had '
        f'{len(raw)} customers and lost {REVENUE*raw.Response.sum()-COST*len(raw):,.0f} MU. '
        f'The {len(excluded)} cleaning exclusions include {int(excluded.Response.sum())} responders; '
        f'the analytical profit total therefore differs from the original by '
        f'{(REVENUE*y.sum()-COST*len(y))-(REVENUE*raw.Response.sum()-COST*len(raw)):,.0f} MU. '
        'All subsequent policy comparisons use the same cleaned cohort. These revenues are not '
        'net product margins; unlisted fulfillment, incentive or overhead costs would raise the break-even rate.')

    heading(payload,'b. Who responds? Associations, effects and multiplicity')
    records=[]
    categorical=['Education','Marital_Status','TotalChildren']
    numerical=['Income','Recency','TotalSpending','NumWebVisitsMonth','Age','Customer_Tenure_Days']
    for feature in categorical:
        records.append({'Attribute':feature,**categorical_test(data[feature],y)})
    for feature in numerical:
        records.append({'Attribute':feature,**numerical_test(data[feature],y)})
    associations=pd.DataFrame(records)
    associations['Holm p']=holm_adjust(associations['p used'])
    associations['Significant 5%']=associations['Holm p']<.05
    paragraph(payload,'The pre-specified family has nine attribute tests: three categorical and six numerical. '
        'Chi-square tests evaluate categorical association without imposing order. If any expected cell '
        'count is below five, 9,999 response-label permutations replace the asymptotic p-value for the '
        'Holm adjustment, while the chi-square statistic and Cramers V are still reported. '
        'Mann-Whitney U is used for numeric attributes because spending/income are skewed and counts '
        'have ties; it tests distributional ordering, not a mean difference. The two-sided asymptotic '
        'test includes tie correction. Rank-biserial effect = 2U/(n_responder*n_nonresponder)-1: '
        'positive means responders tend to have larger values. It is not a causal effect.')
    show_table(payload,associations[['Attribute','Test','Statistic','df','Effect','Effect type']],
        'Test statistics and effect sizes for every attribute; Cramers V and rank-biserial effects have different interpretations.')
    show_table(payload,associations[['Attribute','Asymptotic p','Permutation p','Min expected','Holm p','Significant 5%']],
        'Holm-Bonferroni correction across all nine tests. Permutation p is used when categorical expected counts are sparse.')
    numerical_summary=associations[associations.Attribute.isin(numerical)][['Attribute','Responder median','Nonresponder median','Effect']]
    show_table(payload,numerical_summary,'Numeric comparisons in original units; positive rank-biserial effect favors higher values among responders.')
    significant=associations.loc[associations['Significant 5%'],'Attribute'].to_list()
    nonsignificant=associations.loc[~associations['Significant 5%'],'Attribute'].to_list()
    paragraph(payload,f'After Holm correction, significant attributes at 5% are '
        f'{", ".join(significant) if significant else "none"}. Attributes not passing that threshold are '
        f'{", ".join(nonsignificant) if nonsignificant else "none"}. '
        'These tests assume independent customer records. Identical profiles do not establish duplicate '
        'people, but their presence makes independence uncertain; nominal p-values remain exploratory.')
    behavioural=['Recency','TotalSpending','NumWebVisitsMonth','Customer_Tenure_Days']
    presented=associations[associations.Attribute.isin(behavioural)].assign(magnitude=lambda d:d.Effect.abs()).sort_values('magnitude',ascending=False).head(2)
    for _,row in presented.iterrows():
        direction='higher' if row.Effect>0 else 'lower'
        paragraph(payload,f'CMO attribute: {row.Attribute}. Responders tend to have {direction} values '
            f'(rank-biserial={row.Effect:+.3f}, Holm p={row["Holm p"]:.3g}; responder median '
            f'{row["Responder median"]:.2f} versus {row["Nonresponder median"]:.2f}). '
            'These are the two largest absolute rank effects among the four selected behavioral/relationship '
            'attributes, giving an interpretable focus rather than choosing a tiny p-value or comparing '
            'incompatible effect-size scales. They describe who responded, not who was persuaded by contact.')
    paragraph(payload,'Statistical significance alone is not practical importance. Inspect effect magnitudes, '
        'group counts and overlap before using an attribute. Small effects may be detectable in this sample '
        'without supporting individual decisions. Associations reuse the full cohort descriptively, are not '
        'a supervised feature-selection step, and do not imply causation. The model feature set below is fixed '
        'separately; it excludes age and marital status despite testing their associations.')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    effect=numerical_summary.set_index('Attribute').Effect.sort_values()
    axes[0].barh(effect.index,effect.values,color='#376e8c');axes[0].axvline(0,color='black',lw=.8)
    axes[0].set(xlabel='Rank-biserial effect (responders minus nonresponders)',title='Numerical associations')
    grouped=data.groupby('Education').Response.agg(['size','mean'])
    axes[1].bar(grouped.index,grouped['mean'],color='#4e958b');axes[1].tick_params(axis='x',rotation=30)
    axes[1].set(ylabel='Observed response rate',title='Education: descriptive category response rates')
    show_figure(payload,fig,'Association effects and an external categorical profile. Group-level rates are not calibrated individual response probabilities.')

    heading(payload,'c. Segment-level view')
    segment_records=[]
    for label in sorted(np.unique(clusters)):
        mask=clusters==label;n=int(mask.sum());responders=int(y[mask].sum());rate=responders/n
        low,high=wilson_interval(responders,n)
        segment_records.append({'Cluster':int(label),'Persona':membership.loc[mask,'Persona'].iloc[0],
            'Customers':n,'Responders':responders,'Response rate':rate,'Wilson low':low,'Wilson high':high,
            'Profit MU':n*(REVENUE*rate-COST),'Profit low MU':n*(REVENUE*low-COST),
            'Profit high MU':n*(REVENUE*high-COST)})
    segments=pd.DataFrame(segment_records)
    show_table(payload,segments[['Cluster','Persona','Customers','Responders','Response rate','Wilson low','Wilson high']],
        'Section 2 cluster response rates and 95% Wilson intervals, joined by unique customer ID.')
    show_table(payload,segments[['Cluster','Profit MU','Profit low MU','Profit high MU']],
        'Repeat-campaign segment profit projections at unchanged rates; interval endpoints transform the Wilson rate limits.')
    cluster_test=categorical_test(clusters,y)
    positive_segments=segments.loc[segments['Profit MU']>0,'Cluster'].to_list()
    least_bad=segments.sort_values('Profit MU',ascending=False).iloc[0]
    paragraph(payload,f'Cluster response association: chi-square={cluster_test["Statistic"]:.4f}, '
        f'df={cluster_test["df"]}, p={cluster_test["p used"]:.4g}, Cramers V={cluster_test["Effect"]:.4f}. '
        'This separate pre-defined segment test is exploratory, outside the nine-attribute Holm family. '
        f'Positive-profit segments at p* are {positive_segments if positive_segments else "none"}. '
        f'The least loss-making segment is cluster {int(least_bad.Cluster)}, projected profit '
        f'{least_bad["Profit MU"]:,.0f} MU: contacting it alone improves on contact-everyone by '
        f'{least_bad["Profit MU"]-(REVENUE*y.sum()-COST*len(y)):,.0f} MU but still loses money. '
        'Do not call the least negative segment profitable. The economically positive-segment rule '
        f'contacts nobody and avoids the {COST*len(y)-REVENUE*y.sum():,.0f} MU cleaned-cohort loss. '
        'These full-sample projections assume repeat-campaign response rates transfer. The policy comparison '
        'selects the segment with the highest total profit in each outer training fold, then evaluates it on the held-out fold.')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    axes[0].errorbar(segments.Cluster,segments['Response rate'],
        yerr=np.vstack([segments['Response rate']-segments['Wilson low'],segments['Wilson high']-segments['Response rate']]),fmt='o',capsize=5)
    axes[0].axhline(BREAK_EVEN,color='#b4653b',ls='--',label='Break even')
    axes[0].set(xlabel='Cluster',ylabel='Response rate',title='Segment response with Wilson 95% intervals');axes[0].legend()
    axes[1].bar(segments.Cluster.astype(str),segments['Profit MU'],color='#376e8c')
    axes[1].axhline(0,color='black',lw=.8);axes[1].set(xlabel='Cluster',ylabel='Projected repeat profit MU',title='Whole-segment contact policies')
    show_figure(payload,fig,'Neither whole segment reaches break even. A significant difference between segment rates need not make either policy profitable.')

    heading(payload,'d.i. Availability, leakage and preprocessing audit')
    audit=feature_availability(data,membership,reference_date)
    assert set(audit.Feature)==set(data.columns)|{'Cluster','Persona'}
    for offset in range(0,len(audit),10):
        show_table(payload,audit.iloc[offset:offset+10].drop(columns='Primary model'),
            f'Feature availability audit, rows {offset+1}-{min(offset+10,len(audit))}. Every supplied and Section 2-derived column is covered.')
    dax_audit=pd.DataFrame([
        {'Power BI source':'Customer Count','Treatment':'Report-context count; not a customer predictor; constant 1 at unique-ID granularity'},
        {'Power BI source':'Total Spending / Customer Spending','Treatment':'Behavior-derived context sum; individual values duplicate TotalSpending; exclude aggregates'},
        {'Power BI source':'Average Spending / Average Income','Treatment':'Report-context behavioral averages; not row features; group features would require explicit time cutoffs'},
        {'Power BI source':'Campaign Response Rate','Treatment':'Target-derived: equals Response at unique-ID context; group values leak if calculated from validation outcomes'},
        {'Power BI source':'Correlation X / Correlation Y','Treatment':'Disconnected attribute-name tables, not customer features'},
        {'Power BI source':'Pearson Correlation','Treatment':'Unsupervised report-context summary of behavioral features, not a customer predictor'}])
    show_table(payload,dax_audit,'Additional audit of every supplied DAX measure/table. They are report calculations, not extra columns in the cleaned CSV.')
    paragraph(payload,'The native Power BI dashboard uses the Campaign Response Rate measure, '
        'which divides SUM(Response) by COUNTROWS(Marketing). The diagnostic recomputes this measure per '
        'customer ID from the cleaned records. Because there is one row per ID, its value equals the '
        'outcome of that customer in the pilot. It is unavailable before that campaign and would leak the '
        'target. The primary predictors exclude the measure and the raw outcome.')
    paragraph(payload,'Confirmed leakage control: Response is the outcome being predicted and must never '
        'enter retrospective model inputs. Its being known after the pilot does not make it a valid '
        'predictor of that same pilot. No saved Section 2 engineered feature is computed from Response. '
        'AcceptedCmp1-5 are not declared leakage merely because they correlate with Response; their '
        'chronology is undocumented, so they are excluded from primary models and considered only in '
        'a labeled prior-history sensitivity analysis. A previous pilot response could be a valid '
        'feature for a genuinely later campaign, but there are no second-campaign labels here to validate that use.')
    paragraph(payload,'The main temporal assumption is substantive: purchasing history, recency, web visits '
        'and complaints must be frozen before the campaign being modeled. The snapshot lacks event timestamps, '
        'so this cannot be certified from the CSV. Availability before the next campaign does not prove '
        'availability before the pilot. Reconstruct timestamped cutoffs before production. All next-campaign '
        'projections assume stable response behavior and offer economics, not a demonstrated temporal transfer.')
    paragraph(payload,f'For supervised modeling, the {int(data.Income_Imputed.sum())} Income_Imputed rows are restored to missing and '
        'each training fold fits median imputation, a missingness indicator, log(1+x) for income/product spending, '
        'and nominal Education encoding. Logistic regression also learns standardization inside the fold; '
        'the forest uses no scaling. The cleaned CSV is not edited. Global Section 2 outlier exclusions '
        f'define the fixed {len(data):,}-person analysis cohort, so evaluation is conditional on that curation. '
        'ID, cluster/persona, raw date, age, marital status, constant economics, response and campaign-history '
        'columns never enter the primary predictor matrix. Education, income and children can still act as '
        'demographic proxies; excluding age/marital status alone does not establish fair targeting.')

    heading(payload,'d.ii. Five-fold response-model evaluation')
    paragraph(payload,'Models have fixed settings: logistic regression C=1, no class reweighting, maximum '
        '2,000 iterations; library random forest with 200 trees, max depth 8, minimum leaf size 5, '
        'sqrt feature sampling and no class reweighting. Section 3 explicitly permits the library forest. '
        'Both use exactly the same five outer stratified group folds. Exact predictor-pattern duplicates '
        'stay in one fold; these groups are not asserted to be known individuals or households. '
        'Within each outer training set, five inner stratified group folds generate raw OOF probabilities '
        'for sigmoid calibration. The calibrator sees only training OOF scores and training outcomes; '
        'the final base fit uses the outer training rows only. The outer test outcomes never fit '
        'preprocessing, calibration, model choice or thresholds. No fitted model is saved.')
    predictions=nested_response_predictions(data,clusters)
    probabilities=predictions['probability']
    frame=predictor_frame(data);group_count=len(np.unique(predictions['groups']))
    grouping=pd.DataFrame({'Group':predictions['groups'],'Response':y}).groupby('Group').Response.agg(['size','nunique'])
    repeated_groups=grouping[grouping['size']>1]
    mixed_groups=int((repeated_groups['nunique']>1).sum())
    paragraph(payload,f'There are {len(data)} rows but {group_count} distinct primary predictor patterns; '
        f'{len(data)-group_count} repeated pattern rows are protected from train/validation overlap. '
        'Stratification is approximate under the non-overlapping-group constraint. This conservative '
        f'There are {len(repeated_groups)} repeated-pattern groups containing '
        f'{int(repeated_groups["size"].sum())} rows, and {mixed_groups} of those groups contain '
        'different Response values. Pattern matches can arise from zero-heavy spending and integer '
        'behavioral counts; they are not verified duplicate customers. Grouped CV asks how the model '
        'handles unseen predictor patterns. Ordinary stratified CV instead allows familiar patterns '
        'among other customer IDs. Neither interpretation is automatically correct for every deployment; '
        'the row-wise sensitivity below makes this choice visible.')
    score_rows=[{'Model':name,**probability_metrics(y,p)} for name,p in probabilities.items()]
    pooled=pd.DataFrame(score_rows)
    summary=predictions['fold_metrics'].groupby('Model')[['ROC-AUC','PR-AP','PR trapezoid','Brier']].agg(['mean','std'])
    show_table(payload,pooled,'Pooled outer-OOF model performance. PR-AP is noninterpolated average precision; PR trapezoid is reported separately.')
    fold_summary=summary.copy();fold_summary.columns=[metric+' '+stat for metric,stat in fold_summary.columns]
    show_table(payload,fold_summary.reset_index(),'Five-fold means and sample SD; pooled nonlinear metrics can differ slightly from means of fold metrics.')
    show_table(payload,predictions['fold_metrics'][['Fold','Model','Validation rows','Validation response rate','ROC-AUC','PR-AP']],
        'Every outer validation fold and its positive-class prevalence. All comparisons share these folds.')
    paragraph(payload,f'Random-classifier PR reference is the positive prevalence, {y.mean():.4f}. '
        'AP integrates precision using recall increments without trapezoidal interpolation; the two PR '
        'summaries are not interchangeable. ROC-AUC has a random reference of 0.5. Brier score '
        'measures probabilistic squared error, where smaller is better. Rank metrics alone do not '
        'establish probability calibration or targeting profit.')
    leakage=pd.DataFrame([
        {'Logistic input':'Primary clean predictors','ROC-AUC':roc_auc_score(y,predictions['raw_probability']['Logistic regression']),
         'PR-AP':average_precision_score(y,predictions['raw_probability']['Logistic regression'])},
        {'Logistic input':'Leakage diagnostic: add Campaign Response Rate (by ID)','ROC-AUC':roc_auc_score(y,predictions['leaked_probability']),
         'PR-AP':average_precision_score(y,predictions['leaked_probability'])},
        {'Logistic input':'Sensitivity only: add AcceptedCmp1-5','ROC-AUC':roc_auc_score(y,predictions['historical_probability']),
         'PR-AP':average_precision_score(y,predictions['historical_probability'])}])
    show_table(payload,leakage,'Paired leakage and history checks: same logistic settings, raw probabilities and outer folds; only the added columns differ.')
    paragraph(payload,f'Adding the dashboard measure produces ROC-AUC={leakage.iloc[1]["ROC-AUC"]:.4f} '
        f'versus {leakage.iloc[0]["ROC-AUC"]:.4f} with the primary predictors. Only the leakage diagnostic uses '
        'the measure. The historical-campaign sensitivity is not a primary model or '
        'evidence that the fields are safe: a provenance check must establish their earlier timing. '
        'Correlations or improved ROC-AUC alone cannot establish whether a feature leaks future information.')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,p in probabilities.items():
        fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p)
        axes[0].plot(fpr,tpr,label=name);axes[1].plot(recall,precision,label=name)
    axes[0].plot([0,1],[0,1],'k--',lw=.8);axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves')
    axes[1].axhline(y.mean(),color='black',ls='--',lw=.8,label='Random prevalence')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision-recall curves')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    show_figure(payload,fig,'Outer-OOF discrimination curves for both calibrated primary models.')
    fig,ax=plt.subplots(figsize=(7,4))
    for name,p in probabilities.items():
        observed,predicted=calibration_curve(y,p,n_bins=8,strategy='quantile')
        ax.plot(predicted,observed,'o-',label=name)
    ax.plot([0,1],[0,1],'k--',label='Perfect calibration');ax.axvline(BREAK_EVEN,color='gray',ls=':')
    ax.set(xlabel='Mean predicted probability',ylabel='Observed response fraction',title='Held-out reliability (quantile bins)')
    ax.legend(fontsize=8)
    show_figure(payload,fig,'Reliability diagnostic: sigmoid calibration is fitted inside training folds, not on these held-out responses. Quantile bins can still be noisy.')

    heading(payload,'Ordinary stratified-CV sensitivity',3)
    paragraph(payload,'This sensitivity repeats the entire five-outer/five-inner procedure using ordinary '
        'stratified folds at both levels. Preprocessing, calibration and model choice remain training-only; '
        'models within a protocol share its folds. Hyperparameters and seed are unchanged. '
        'The grouped analysis remains the primary policy; the more favorable protocol is not selected '
        'after comparing profits. Row-wise overlap is a diagnostic, not proof of person-level leakage.')
    plain=nested_response_predictions(data,clusters,cv_mode='stratified')
    sensitivity_scores=[];cv_policy_rows=[]
    for label,run in [('Grouped primary',predictions),('Ordinary stratified sensitivity',plain)]:
        for name,q in run['probability'].items():
            sensitivity_scores.append({'CV protocol':label,'Model':name,**probability_metrics(y,q)})
        entry=policy_metrics(label,run['model_contact'],y,run['chosen_probability'])
        ci_low,ci_high=group_bootstrap_profit(run['model_contact'],y,run['groups'])
        entry.update({'95% low MU':ci_low,'95% high MU':ci_high})
        cv_policy_rows.append(entry)
    cv_sensitivity=pd.DataFrame(sensitivity_scores)
    cv_policies=pd.DataFrame(cv_policy_rows)
    show_table(payload,cv_sensitivity,'Grouped and ordinary stratified CV: identical modeling choices, different validation populations.')
    show_table(payload,cv_policies[['Policy','Contacts','Observed responders','OOF profit MU','Forecast profit MU','95% low MU','95% high MU']],
        'Cost-threshold policy under each CV protocol. Both intervals use predictor-profile resampling and remain conditional on the held-out scores.')
    show_table(payload,pd.concat([predictions['overlap'],plain['overlap']],ignore_index=True),
        'Predictor-profile overlap between outer training and validation sets; grouped CV has none by construction.')

    heading(payload,'d.iii. Gains, lift and profit thresholds')
    selected_name=pooled.sort_values(['PR-AP','ROC-AUC'],ascending=False).iloc[0].Model
    p=probabilities[selected_name]
    optimum=threshold_optimum(p,y)
    optimum_mask=p>=optimum['threshold']
    cost_mask=p>BREAK_EVEN
    extra_mask=optimum_mask & ~cost_mask
    extra_n=int(extra_mask.sum())
    if extra_n:
        band_mean=float(p[extra_mask].mean());band_observed=float(y[extra_mask].mean())
        band_profit=float(np.sum(REVENUE*y[extra_mask]-COST))
        calibration_note=(f'In the additional score band from {optimum["threshold"]:.4f} through '
            f'{BREAK_EVEN:.4f}, {extra_n} customers have mean predicted response {band_mean:.2%} '
            f'but observed response {band_observed:.2%}; they contribute {band_profit:,.0f} MU '
            'additional observed profit. This band is underpredicted in this historical evaluation. ')
    else:
        calibration_note='The empirical optimum adds no customers below the analytic threshold in this run. '
    calibration_points=[]
    for name,q in probabilities.items():
        observed_bins,predicted_bins=calibration_curve(y,q,n_bins=8,strategy='quantile')
        calibration_points.extend({'Model':name,'Mean predicted':float(x),'Observed response':float(z)}
                                  for x,z in zip(predicted_bins,observed_bins))
    calibration_bins=pd.DataFrame(calibration_points)
    show_table(payload,predictions['selection'],
        'Model choice, best segment by training profit, and threshold sensitivity in each outer training fold. '
        'The primary model policy uses the fixed cost threshold p*.')
    paragraph(payload,f'For descriptive curves only, {selected_name} has the largest pooled primary AP. '
        f'The empirical maximum on its pooled OOF curve is {optimum["profit"]:,.0f} MU, '
        f'at probability threshold {optimum["threshold"]:.4f} and {optimum["contacts"]} contacts, '
        f'versus the analytic p*={BREAK_EVEN:.4f}. Whole tied-score blocks are selected together; '
        'equal-profit cutoffs prefer fewer contacts. This optimum reuses the evaluation labels and is '
        'optimistic: it is not the independently evaluated policy profit and is not presented as a '
        'guaranteed deployment threshold. The probability-based expected-profit curve peaks at the '
        'p* decision set when probabilities are used as calibrated forecasts. Differences in the '
        'empirical peak can reflect finite-sample noise, imperfect calibration and threshold selection; '
        'they are not proof that campaign costs imply a different theoretical break-even rate.')
    paragraph(payload,calibration_note+'The neighboring quantile-bin points in the reliability plot '
        'show where prediction and observed frequency differ; the bin table below makes them explicit. '
        'A few coarse bins do not resolve calibration exactly at a threshold. This particular band '
        'was identified after inspecting the empirical optimum, so its apparent benefit is also '
        'selection-sensitive. It supports a local explanation for this observed peak, not a guarantee '
        'that lowering the threshold or refitting calibration improves a future campaign. '
        'The economically correct threshold for well-calibrated probabilities remains 3/11.')
    show_table(payload,calibration_bins,'Values underlying the held-out reliability plot. These are descriptive bins, not a calibration fit on validation outcomes.')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,q in probabilities.items():
        order=np.argsort(-q,kind='stable');fraction=np.arange(1,len(y)+1)/len(y)
        gain=np.cumsum(y[order])/y.sum()
        axes[0].plot(np.r_[0,fraction],np.r_[0,gain],label=name)
        axes[1].plot(fraction,gain/fraction,label=name)
    axes[0].plot([0,1],[0,1],'k--',label='Random');axes[1].axhline(1,color='black',ls='--')
    axes[0].set(xlabel='Fraction contacted by score rank',ylabel='Fraction of all responders captured',title='Cumulative gains')
    axes[1].set(xlabel='Fraction contacted',ylabel='Cumulative lift versus random',title='Lift')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    show_figure(payload,fig,'OOF gains and lift. Within tied scores, intermediate ranks are illustrative; deployable threshold optima keep ties together.')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for name,q in probabilities.items():
        order=np.argsort(-q,kind='stable');fraction=np.r_[0,np.arange(1,len(y)+1)/len(y)]
        ax.plot(fraction,np.r_[0,np.cumsum(REVENUE*y[order]-COST)],label=name+' observed OOF')
        ax.plot(fraction,np.r_[0,np.cumsum(REVENUE*q[order]-COST)],ls='--',label=name+' probability forecast')
    ax.scatter([optimum['contacts']/len(y)],[optimum['profit']],color='black',marker='x',s=60,label='Descriptive OOF maximum')
    ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='Fraction contacted by score rank',ylabel='Campaign profit MU',title='Profit versus contact fraction')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    show_figure(payload,fig,'Solid curves use observed held-out outcomes; dashed curves use calibrated probability forecasts. Optimizing the solid curve on all OOF labels gives an optimistic diagnostic peak.')

    heading(payload,'d.iv. Four policies and uncertainty')
    adaptive=predictions['chosen_probability'];main_mask=predictions['model_contact']
    policies=pd.DataFrame([
        policy_metrics('Contact everyone',np.ones(len(y),bool),y,adaptive),
        policy_metrics('Contact no one',np.zeros(len(y),bool),y,adaptive),
        policy_metrics('Best segment by training profit',predictions['best_segment_contact'],y,adaptive),
        policy_metrics('Model policy: calibrated p > p*',main_mask,y,adaptive)])
    show_table(payload,policies[['Policy','Contacts','Observed responders','Expected responders']],
        'Policy contacts and responders. Observed responders are held-out outcomes; expected responders sum cross-fitted probabilities.')
    show_table(payload,policies[['Policy','Cost MU','OOF profit MU','Forecast profit MU']],
        'Same-cohort policy economics. OOF profit estimates a repeat-campaign planning profit under stationarity; forecast profit substitutes calibrated probabilities for observed outcomes.')
    supplementary_policies = pd.DataFrame([
        policy_metrics('Positive-profit segments only',predictions['profitable_segment_contact'],y,adaptive),
        policy_metrics('Training-tuned threshold',predictions['tuned_contact'],y,adaptive),
    ])
    show_table(payload,supplementary_policies,
        'Supplementary policies. Both rules use outer-training outcomes for selection and are evaluated on held-out folds.')
    low,high=group_bootstrap_profit(main_mask,y,predictions['groups'])
    main=policies.iloc[-1]
    paragraph(payload,f'The main model policy chooses between logistic regression and random forest '
        'using only inner training OOF AP, then contacts when calibrated response probability exceeds '
        f'{BREAK_EVEN:.2%}. Its cross-fitted observed profit is {main["OOF profit MU"]:,.0f} MU '
        f'for {int(main.Contacts)} contacts and {int(main["Observed responders"])} responders; '
        f'its model-based forecast is {main["Forecast profit MU"]:,.2f} MU. '
        f'A 10,000-replicate predictor-profile group bootstrap gives a percentile 95% interval '
        f'[{low:,.2f}, {high:,.2f}] MU for the observed-profit projection. Groups are resampled '
        'with replacement and each replicate is normalized to the original cohort size via a '
        'profit-per-row ratio. This preserves duplicate-pattern grouping. The interval conditions on '
        'the cross-fitted predictions and does not refit models, calibrators or policy selection in '
        'each replicate; it omits full training uncertainty, future response drift and causal uncertainty.')
    profile_columns=['Income','Recency','TotalSpending','TotalPurchases','NumCatalogPurchases',
                     'NumWebVisitsMonth','TotalChildren','Customer_Tenure_Days']
    target_profile=pd.DataFrame({'Attribute':profile_columns,
        'Contacted mean':[float(data.loc[main_mask,c].mean()) for c in profile_columns],
        'Not contacted mean':[float(data.loc[~main_mask,c].mean()) for c in profile_columns]})
    show_table(payload,target_profile,'Original-unit profile of the cross-fitted model-targeted group; this is an observed description, not a causal explanation.')
    target_segments=membership.assign(Contact=main_mask).groupby(['Cluster','Persona']).Contact.agg(['sum','count']).reset_index()
    show_table(payload,target_segments.rename(columns={'sum':'Contacts','count':'Segment size'}),
        'Model targeting within the two Section 2 personas; the rule need not contact an entire segment.')
    fig,ax=plt.subplots(figsize=(8,4))
    labels=['Everyone','No one','Positive segments','Model p*']
    bars=ax.bar(labels,policies['OOF profit MU'],color=['#b66d52','#9a9a9a','#9a9a9a','#376e8c'])
    ax.errorbar(3,main['OOF profit MU'],yerr=np.array([[main['OOF profit MU']-low],[high-main['OOF profit MU']]]),
        fmt='none',ecolor='black',capsize=5)
    ax.axhline(0,color='black',lw=.8);ax.set(ylabel='OOF profit projection MU',title='Four policies on the same cleaned cohort')
    show_figure(payload,fig,'Policy profit and the main model policy group-bootstrap 95% interval. This is a conditional historical projection, not estimated causal lift.')

    heading(payload,'e. CMO recommendation and experimental design')
    decision='a small, controlled model-targeted pilot' if main['OOF profit MU']>0 else 'no broad repeat campaign; an exploratory test only if its learning value justifies the cost'
    paragraph(payload,f'Recommend {decision}, rather than a blanket campaign or contact of a whole '
        'cluster. Do not treat the pooled curve maximum as an independent profit estimate. Use fresh '
        'pre-contact data, validate timing and calibration, apply consent/opt-outs, and monitor actual '
        'profit. The main cost-based model rule is fixed before seeing outer validation outcomes; '
        'the best pooled model and descriptive profit maximum are reported separately, not used to '
        'retroactively choose the main policy after its test results are known.')
    paragraph(payload,'A response model estimates who accepts an offer when contacted. It does not '
        'estimate who buys because of the campaign: willing buyers may purchase without contact. '
        'For the next pilot, randomize eligible scored customers between contact and no-contact groups. '
        'Measure comparable purchases or revenue in both groups over the same follow-up window, '
        'not a campaign-specific acceptance field that exists only for contacted customers. '
        'The difference in mean revenue, less 3 MU contact cost per treated customer, estimates '
        'incremental profit. Include substitution and fulfillment costs if relevant. Use intention-to-treat '
        'analysis, record assignment and timing, and choose sample size from a meaningful minimum '
        'profit difference rather than inventing a guaranteed return or an arbitrary power claim.')
    heading(payload,'Prospective sample-size planning (illustrative)',3)
    trial_plans=pd.DataFrame([trial_power_plan(max(2,int(main.Contacts)),gain_mu=gain) for gain in [.5,1.,2.]])
    show_table(payload,trial_plans,'Approximate prospective design sensitivity. Minimum worthwhile gains are explicit business assumptions, not effects estimated from the contacted pilot.')
    paragraph(payload,'For a shared binary purchase outcome measured in both randomized arms, incremental '
        'profit per treated customer is g = 11(p_contact - p_control) - 3. The test is one-sided '
        'H0: g <= 0, not merely equality of response rates. For an illustrative worthwhile true gain m '
        'of 1 MU/contact, alpha=0.05 and target power=0.80, use the Bernoulli variance bound 1/4 '
        'in each arm. Equal-arm normal/Wald planning gives n = ceil[2*(1/4)*11^2*'
        '(z_0.95+z_0.80)^2/m^2] per arm. The table shows the required size, approximate power '
        'with the available split, and the gain detectable with 80% power. '
        'This is conservative approximate planning for independent purchase outcomes with constant '
        '11 MU revenue. It does not infer an untreated conversion rate from an all-contacted pilot. '
        'The CMO must agree the minimum gain; use real control variance and allow for clustering, '
        'noncompliance or other costs when finalizing the experiment. The assignment does not '
        'mandate this calculation; it prevents presenting a convenient half-split as adequately powered.')
    paragraph(payload,'Ethical concern: using age or marital status can exclude or stereotype customers. '
        'They are excluded from the primary model, but income, education and household information '
        'can remain proxies. Use data minimization, a clear outreach purpose, consent and easy opt-out; '
        'restrict access and retention; audit contact rates and missed responders across consented '
        'customer groups before deployment. Do not use the segment or score to deny service. '
        'Removing sensitive columns alone is not proof of fairness.')
    payload['memo']={'pilot':pilot.to_dict(orient='records'),'policies':policies.to_dict(orient='records'),
        'main_policy':main.to_dict(),'profit_interval':[low,high],'break_even':BREAK_EVEN,
        'target_profile':target_profile.to_dict(orient='records'),'target_segments':target_segments.to_dict(orient='records'),
        'segments':segments.to_dict(orient='records'),'model_metrics':pooled.to_dict(orient='records'),
        'selected_models':predictions['selection']['Selected model'].value_counts().to_dict(),
        'curve_model':selected_name,'descriptive_optimum':optimum,'group_count':group_count,
        'chosen_attributes':presented[['Attribute','Effect','Responder median','Nonresponder median']].to_dict(orient='records'),
        'cv_sensitivity':cv_sensitivity.to_dict(orient='records'),'cv_policies':cv_policies.to_dict(orient='records'),
        'group_diagnostics':{'repeated_groups':len(repeated_groups),'mixed_response_groups':mixed_groups,
                             'rows_in_repeated_groups':int(repeated_groups['size'].sum())},
        'trial_plans':trial_plans.to_dict(orient='records'),
        'calibration_band':{'n':extra_n,'mean_predicted':float(p[extra_mask].mean()) if extra_n else None,
                            'observed_rate':float(y[extra_mask].mean()) if extra_n else None,
                            'observed_profit':float(np.sum(REVENUE*y[extra_mask]-COST))}}
    payload['validation']={'rows':len(data),'positive':int(y.sum()),'folds':5,'unique_groups':group_count,
        'all_held_out':bool(np.all(predictions['fold_id']>=0)),'probabilities_finite':bool(np.isfinite(adaptive).all()),
        'primary_features':MODEL_FEATURES,'leaked_auc':float(leakage.iloc[1]['ROC-AUC']),
        'clean_raw_auc':float(leakage.iloc[0]['ROC-AUC'])}
    print('Section 3 completed: all analyses and figures are in notebook memory; no models or result files saved.',flush=True)
    return payload
