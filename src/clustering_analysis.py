"""Reproducible Section 2 experiments. Results and plots stay in notebook memory."""
import os
import sys
sys.dont_write_bytecode = True
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import gettempdir
import hashlib
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR', str(Path(gettempdir()) / 'retail-campaign-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
from scipy.stats import chi2_contingency
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (silhouette_score, adjusted_rand_score, davies_bouldin_score,
                             calinski_harabasz_score)
from sklearn.neighbors import NearestNeighbors
from segmentation import *

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'figure.dpi': 110,
                     'axes.spines.top': False, 'axes.spines.right': False})

# Only the qualitative descriptions of the original scatter geometry are
# reviewed prose. Changed inputs require review; all fitted counts are dynamic.
REVIEWED_GEOMETRY = {
    'Compact': ('compact-clusters.csv', '823322865d4f31b01f15e0c4456de7f1c51cfc9605c97fd6c5e054377110a71d'),
    'Well-separated': ('well-separated-clusters.csv', '8b8b7021b2f560378a0a1f52d495f05ccbbdce532f22065d6f6c46c002bd6702'),
    'Skewed': ('skewed-clusters.csv', '4eea4718f122550a42e22f950d2db0589dc6240e0ed1ef2678704f74ea08bf3a'),
    'Subclusters': ('subclusters.csv', 'a83eb7d88a33c4f25c0a7ccad87bd3f4bc4dcca5a4e30bbb7726967d45f6f3ec'),
}


def heading(payload, text, level=2):
    payload['blocks'].append({'kind': 'heading', 'text': text, 'level': level})
    display(Markdown('#' * level + ' ' + text))


def paragraph(payload, text):
    payload['blocks'].append({'kind': 'paragraph', 'text': text})
    display(Markdown(text))


def formatted(value):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return 'undefined'
        return f'{value:.3g}' if 0 < abs(value) < 1e-4 else f'{value:.4f}'
    return str(value)


def show_table(payload, frame, caption):
    headers = list(map(str, frame.columns))
    rows = [[formatted(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    payload['blocks'].append({'kind': 'table', 'headers': headers, 'rows': rows, 'caption': caption})
    escape = lambda value: str(value).replace('|', '/') .replace('\n', ' ')
    markdown = '| ' + ' | '.join(map(escape, headers)) + ' |\n'
    markdown += '| ' + ' | '.join(['---'] * len(headers)) + ' |\n'
    markdown += '\n'.join('| ' + ' | '.join(map(escape, row)) + ' |' for row in rows)
    display(Markdown(markdown + '\n\n*' + caption + '*'))


def show_figure(payload, fig, caption):
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    png = buffer.getvalue()
    payload['blocks'].append({'kind': 'figure', 'png': png, 'caption': caption})
    display(Image(data=png)); display(Markdown('*' + caption + '*'))


def run_exploration(payload):
    heading(payload, 'Task 1: Marketing data exploration and preprocessing')
    data, audit, metadata = clean_marketing()
    export = ROOT / 'data/processed/customers-cleaned.csv'
    if export.exists():
        verify_powerquery_export(export)
    else:
        raise FileNotFoundError('Restore the supplied verified Power Query export before running Part 2.')
    paragraph(payload, 'Power BI Desktop previously refreshed `power-bi/retail-customer-dashboard.pbix` from the original '
        'CSV in Power BI Desktop and saved with three verified report pages. The actual Power Query-loaded '
        'model export matches the Python cleaning reference for all 2,236 IDs and 38 columns. This notebook '
        'independently reproduces cleaning and reference figures while preserving the supplied native export. '
        'The report appendix includes the native Power BI PDF export and slicer-verification evidence.')
    paragraph(payload, f'The source has {metadata["raw_rows"]} customers. Cleaning retains {metadata["clean_rows"]}; '
        f'the fixed reference date is {metadata["reference_date"]}, the latest enrollment date in the raw data. '
        'Age is reference year minus birth year, an approximation because birth month/day are absent. '
        'Tenure is the number of days from enrollment to that fixed date. Using today would shift features '
        'between runs and place this historical customer snapshot in an unsupported contemporary context.')
    show_table(payload, audit.rename(columns={'step':'Step','affected':'Affected','action':'Action'}),
               'Sequential cleaning audit. Counts refer to the rows available at that step; none are silently discarded.')
    paragraph(payload, f'Income uses a conservative outer Tukey fence Q3 + 3 IQR = '
        f'{metadata["income_upper_fence"]:.2f}, calculated after the age filter and ignoring missing income. '
        f'Only negative or above-fence income rows are removed. Other high incomes are retained; '
        f'missing retained incomes use the median {metadata["income_median"]:.2f} and a flag. '
        'Alone becomes Single, while Absurd and YOLO become Unknown rather than an invented relationship status. '
        'TotalSpending sums all six monetary product columns. TotalPurchases sums web, catalog and store purchases; '
        'deals are a subset of channel purchases and are not counted a second time. TotalChildren sums children and teens. '
        'Response, AcceptedCmp1-5, Complain, cost and revenue are preserved for later analysis but excluded from clustering.')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes[0,:2], ['Education','Marital_Status']):
        counts = data[col].value_counts()
        ax.bar(counts.index, counts.values, color='#376e8c')
        ax.set(title=col, ylabel='Customers'); ax.tick_params(axis='x', rotation=30)
    axes[0,2].hist(data.Age, bins=np.arange(10,101,5), color='#4e958b', edgecolor='white')
    axes[0,2].set(title='Age distribution', xlabel='Age at reference year', ylabel='Customers')
    axes[1,0].hist(data.Income, bins=25, color='#4e958b', edgecolor='white')
    axes[1,0].set(title='Income distribution', xlabel='Recorded income', ylabel='Customers')
    axes[1,1].scatter(data.Income, data.TotalSpending, s=7, alpha=.4, color='#376e8c')
    axes[1,1].set(title='Income versus spending', xlabel='Recorded income', ylabel='Total spending')
    child_means = data.groupby('TotalChildren').TotalSpending.mean()
    axes[1,2].bar(child_means.index.astype(str), child_means.values, color='#bb914b')
    axes[1,2].set(title='Spending by children at home', xlabel='Total children and teens', ylabel='Mean spending')
    show_figure(payload, fig, 'Python reference exploration of categories, age, income, spending and household composition.')
    corr = data[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=60, ha='right')
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='Pearson r')
    show_figure(payload, fig, 'Pearson correlation heatmap in original cleaned units; association does not imply causation.')
    heading(payload, 'Quantified business insights', 3)
    q1,q3 = data.Income.quantile([.25,.75])
    low, high = data[data.Income<=q1], data[data.Income>=q3]
    no_child, child = data[data.TotalChildren==0], data[data.TotalChildren>0]
    edu = data.groupby('Education').agg(n=('ID','size'),spending=('TotalSpending','mean'),income=('Income','mean'))
    married = data.Marital_Status.isin(['Married','Together'])
    grad = (data.Education=='Graduation').sum()
    insights = [
        f'Income and spending have Pearson r={corr.loc["Income","TotalSpending"]:.3f}. The top income quartile '
        f'(n={len(high)}) spends {high.TotalSpending.mean():.2f} on average versus {low.TotalSpending.mean():.2f} '
        f'for the bottom quartile (n={len(low)}), a {high.TotalSpending.mean()/low.TotalSpending.mean():.2f}x ratio. '
        'Offer premium product discovery to higher-spending customers, while testing rather than assuming conversion.',
        f'Customers with no children/teens at home (n={len(no_child)}) spend {no_child.TotalSpending.mean():.2f} on average; '
        f'households with children (n={len(child)}) spend {child.TotalSpending.mean():.2f}. '
        'Household composition may guide product bundles, with inclusive offers and consent-based use of personal attributes.',
        f'Graduation is the largest education category: {grad}/{len(data)} customers ({grad/len(data):.1%}). '
        f'Mean spending is {edu.loc["PhD","spending"]:.2f} for PhD (n={edu.loc["PhD","n"]:.0f}) and '
        f'{edu.loc["Basic","spending"]:.2f} for Basic (n={edu.loc["Basic","n"]:.0f}). '
        'A uniform message may miss different observed purchase patterns; education is an association, not a measure of customer worth.',
        f'Married/Together customers account for {married.sum()}/{len(data)} ({married.mean():.1%}). '
        f'Unknown relationship status remains {int((data.Marital_Status=="Unknown").sum())} rows. '
        'Design household-oriented creative for the large observed audience, while retaining a neutral option for unclassified customers.',
        f'The median age is {data.Age.median():.0f}, with the middle half between '
        f'{data.Age.quantile(.25):.0f} and {data.Age.quantile(.75):.0f}. '
        'This describes the historical sample only; do not extrapolate its age mix to a new market without checking representativeness.',
        f'Total purchases and spending have Pearson r={corr.loc["TotalPurchases","TotalSpending"]:.3f}; '
        f'web visits and spending have r={corr.loc["NumWebVisitsMonth","TotalSpending"]:.3f}. '
        'Traffic and completed purchases are different behaviors; prioritize conversion quality rather than visit count alone.'
    ]
    for text in insights: paragraph(payload,text)
    paragraph(payload, f'Power BI measures supplied: Customer Count = COUNTROWS(Marketing), Total Spending = '
        'SUM(Marketing[TotalSpending]), and Campaign Response Rate = '
        'DIVIDE(SUM(Marketing[Response]), [Customer Count], 0), plus average spending and income. '
        f'The unfiltered checks are {len(data)} customers, total spending {data.TotalSpending.sum():,.0f}, '
        f'and response rate {data.Response.mean():.4%}. Education, Marital_Status and IncomeBand are the required slicers. '
        'The native report uses the DAX Pearson Correlation matrix, which recomputes under slicers. '
        'The optional M correlation table is a refresh-time population summary. The native Education and '
        'IncomeBand selections were verified across pages; PhD plus 75k+ gives 83 customers.')
    return data


def external_association(data, labels, feature, permutations=4999):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(data):
        raise ValueError('Expected one cluster label per data row')
    if not isinstance(permutations, (int, np.integer)) or permutations < 1:
        raise ValueError('permutations must be a positive integer')
    # Encode both axes explicitly, so string, negative or nonconsecutive cluster
    # labels produce the same statistic and permutation sequence up to renaming.
    cluster_codes, cluster_values = pd.factorize(labels, sort=False)
    codes, attribute_values = pd.factorize(data[feature], sort=False)
    if (cluster_codes < 0).any() or (codes < 0).any():
        raise ValueError('External association requires nonmissing labels and attribute values')
    k, r = len(cluster_values), len(attribute_values)
    if min(k, r) < 2:
        raise ValueError('External association requires at least two clusters and attribute categories')
    observed = np.bincount(codes*k+cluster_codes,minlength=r*k).reshape(r,k)
    chi2,p,dof,expected = chi2_contingency(observed, correction=False)
    n = observed.sum()
    v = np.sqrt(chi2 / (n * min(observed.shape[0]-1,observed.shape[1]-1)))
    # Permutation conditions on observed margins and handles rare complaint cells.
    rng = np.random.default_rng(SEED)
    exceed = 0
    for _ in range(permutations):
        shuffled = rng.permutation(cluster_codes)
        shuffled_table = np.bincount(codes*k+shuffled,minlength=r*k).reshape(r,k)
        value = np.sum((shuffled_table-expected)**2/expected)
        exceed += value >= chi2-1e-12
    return {'Attribute':feature,'Chi-square':chi2,'df':dof,'Asymptotic p':p,
            'Permutation p':(exceed+1)/(permutations+1),'Cramers V':v,
            'Min expected':expected.min(),'Cells expected <5':int((expected<5).sum())}


def reviewed_personas(profile):
    """Names reviewed for the observed two-cluster profiles, not arbitrary IDs."""
    if len(profile) != 2 or not profile.index.is_unique:
        raise ValueError('Persona names require review when the number of clusters changes from two')
    ordered = profile.sort_values(['TotalSpending', 'Income'], kind='stable')
    lower, higher = ordered.iloc[0], ordered.iloc[1]
    if not (higher.Income > lower.Income and higher.TotalPurchases > lower.TotalPurchases
            and lower.TotalChildren > higher.TotalChildren):
        raise ValueError('Cluster profiles changed: review persona names before exporting membership')
    names = ['Budget-conscious family households', 'Affluent active shoppers']
    mapping = dict(zip(ordered.index, names))
    assert len(set(mapping.values())) == len(mapping)
    return mapping


def run_part2():
    payload={'blocks':[]}
    data=run_exploration(payload)
    heading(payload,'Task 2: K-Means from scratch')
    paragraph(payload, 'Clustering features: '+', '.join(FEATURES)+'. Income, TotalSpending and TotalPurchases '
        'use log(1+x); every selected feature is then standardized to mean zero and unit population variance. '
        'Log transforms limit right-tail dominance without deleting ordinary affluent customers. '
        'Income, spending and purchase count are correlated and intentionally describe different facets of economic activity; '
        'their overlap means this is not an equal weighting of independent business concepts. '
        'ID, birth year, raw product/channel duplicates, education, relationship status, Complain, imputation flags, '
        'Response, AcceptedCmp1-5 and every campaign-derived feature are excluded. '
        'All preprocessing is unsupervised on this descriptive population; these are not held-out prediction scores.')
    paragraph(payload, 'Without scaling, income and monetary totals would dominate squared Euclidean distance '
        'over age and child counts. One-hot columns impose arbitrary equal distances between categories; '
        'many levels give an attribute more dimensions, and centroids become fractional category mixtures. '
        'Z-scoring rare dummy columns can further overweight rare categories. We instead reserve categorical '
        'attributes for profiling and external association checks. K-prototypes or a mixed-data distance '
        'would be preferable if categorical structure were the primary segmentation objective.')
    paragraph(payload, 'The implementation uses D-squared k-means++ seeding, Euclidean nearest-center assignment, '
        'mean updates, tolerance 1e-6, at most 300 iterations, and ten restarts per main fit. '
        'An empty cluster takes a farthest residual point from a donor with at least two members; '
        'a point is not donated twice. The lowest-inertia restart is retained. '
        f'Stability uses five independent seeds ({SEED}-{SEED+4}), five restarts each, and all ten pairwise ARIs on the same rows. '
        'This measures initialization stability, not robustness to sampling new customers.')
    X,_=customer_matrix(data)
    records=[]; candidates={}
    for k in range(2,11):
        fit=ManualKMeans(k,n_init=10,random_state=SEED).fit(X)
        labels=fit.labels_
        repeats=[ManualKMeans(k,n_init=5,random_state=seed).fit(X).labels_ for seed in range(SEED,SEED+5)]
        aris=[adjusted_rand_score(a,b) for a,b in combinations(repeats,2)]
        records.append({'k':k,'Inertia':fit.inertia_,'Silhouette':silhouette_score(X,labels),
            'ARI mean':np.mean(aris),'ARI SD':np.std(aris,ddof=1),'Iterations':fit.n_iter_,
            'Smallest cluster':int(np.bincount(labels).min())})
        candidates[k]=fit
        print(f'Manual K-Means k={k} completed.',flush=True)
    search=pd.DataFrame(records)
    stable=search[search['ARI mean']>=.8]
    pool=stable if len(stable) else search
    cutoff=pool.Silhouette.max()-.02
    chosen=int(pool[pool.Silhouette>=cutoff].k.min())
    model=candidates[chosen]; labels=model.labels_
    show_table(payload,search,'Manual K-Means: elbow, exact silhouette and initialization stability for every k=2,...,10.')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    axes[0].plot(search.k,search.Inertia,'o-');axes[0].set(xlabel='k',ylabel='Inertia',title='Elbow')
    axes[1].plot(search.k,search.Silhouette,'o-');axes[1].set(xlabel='k',ylabel='Silhouette',title='Separation')
    axes[2].errorbar(search.k,search['ARI mean'],yerr=search['ARI SD'],fmt='o-',capsize=3)
    axes[2].set(xlabel='k',ylabel='Pairwise ARI',title='Stability across seeds',ylim=(-.05,1.05))
    for ax in axes: ax.axvline(chosen,color='gray',ls='--');ax.grid(alpha=.2)
    show_figure(payload,fig,f'Choosing k: the vertical line marks the selected {chosen} segments.')
    paragraph(payload, f'The predeclared rule first retains k with mean stability ARI at least 0.8 '
        f'(falling back to all k if none qualify), then chooses the smallest k within 0.02 silhouette '
        f'of the best eligible score. This selects k={chosen}. The inertia elbow is shown as a secondary '
        'diagnostic rather than a second optimization target. Inertia must decrease as k rises; the elbow is '
        'subjective and does not establish true customer types. A small number of segments is easier to '
        'name and operationalize; additional subdivisions should justify distinct actions and enough customers '
        'to evaluate those actions. Even a stable solution can be a coarse simplification of a continuous population.')
    library=KMeans(n_clusters=chosen,init='k-means++',n_init=10,random_state=SEED,tol=1e-6,max_iter=300).fit(X)
    initial=ManualKMeans(chosen)._initialize(X,np.random.default_rng(SEED))
    custom_matched=ManualKMeans(chosen,init=initial).fit(X)
    library_matched=KMeans(n_clusters=chosen,init=initial,n_init=1,tol=1e-6,max_iter=300,algorithm='lloyd').fit(X)
    verification=pd.DataFrame([
        {'Comparison':'Independent ten-restart fits','Manual inertia':model.inertia_,'sklearn inertia':library.inertia_,
         'Relative gap':abs(model.inertia_-library.inertia_)/library.inertia_,
         'ARI':adjusted_rand_score(labels,library.labels_)},
        {'Comparison':'Identical initial centers','Manual inertia':custom_matched.inertia_,'sklearn inertia':library_matched.inertia_,
         'Relative gap':abs(custom_matched.inertia_-library_matched.inertia_)/library_matched.inertia_,
         'ARI':adjusted_rand_score(custom_matched.labels_,library_matched.labels_)}])
    show_table(payload,verification,'Verification against sklearn. Identical initialization isolates the Lloyd implementation from seeding differences.')
    paragraph(payload, 'The independent comparison may reach different local minima: sklearn k-means++ uses '
        'a different RNG and can use greedy seeding trials. Equal random-state numbers do not imply equal '
        'initial centers. The matched-center comparison is therefore the direct implementation check. '
        'ARI is label-permutation invariant; inertia is calculated in the same transformed feature space.')
    assert verification.iloc[1]['ARI']>.99 and verification.iloc[1]['Relative gap']<1e-4
    # An intentional duplicate-center initialization exercises empty-cluster repair.
    toy=np.array([[0.,0.],[0.,1.],[8.,8.],[8.,9.],[20.,20.],[20.,21.]])
    repaired=ManualKMeans(3,init=np.zeros((3,2))).fit(toy)
    assert len(np.unique(repaired.labels_))==3 and np.isfinite(repaired.inertia_)
    assert np.allclose(model.inertia_,np.sum((X-model.cluster_centers_[labels])**2))
    paragraph(payload,'Validation checks passed: matched-center agreement, direct recomputation of inertia, '
        'and a duplicate-initial-center test that forces empty-cluster repair. No fitted model is saved.')
    profiled=data.assign(Cluster=labels)
    profile=profiled.groupby('Cluster')[FEATURES].mean()
    profile.insert(0,'Customers',profiled.groupby('Cluster').size())
    personas=reviewed_personas(profile)
    paragraph(payload,'The two persona names are explicitly mapped after reviewing the original-unit profiles. '
        'They attach to lower- versus higher-spending profiles rather than arbitrary numerical cluster IDs. '
        'Checks require the higher-spending group to have higher income and purchases, and the lower-spending '
        'group to have more children. Names are unique. A changed number of clusters or reversed profile '
        'relationships raises a review error instead of silently assigning an unsuitable fallback persona.')
    membership=pd.DataFrame({'ID':data.ID,'Cluster':labels,'Persona':[personas[int(c)] for c in labels]})
    membership.to_csv(ROOT / 'data/processed/customer-segments.csv', index=False)
    # Narrow profile tables preserve legibility in both notebook and PDF.
    for columns in [['Customers','Income','Age','TotalSpending','TotalPurchases'],
                    ['Customers','Recency','TotalChildren','Customer_Tenure_Days','NumWebVisitsMonth']]:
        show_table(payload,profile[columns].reset_index(),'Cluster means in original units (never standardized units).')
    persona_table=pd.DataFrame([{'Cluster':c,'Persona':name,'Customers':int(profile.loc[c,'Customers'])} for c,name in personas.items()])
    show_table(payload,persona_table,'Descriptive personas: exploratory business shorthand, not intrinsic customer identities.')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for c in range(chosen):
        subset=profiled[profiled.Cluster==c]
        axes[0].scatter(subset.Income,subset.TotalSpending,s=8,alpha=.5,label=f'C{c}')
    axes[0].set(xlabel='Income',ylabel='Total spending',title='Clusters in original units');axes[0].legend()
    heat=profile[FEATURES].copy()
    heat=(heat-data[FEATURES].mean())/data[FEATURES].std(ddof=0)
    axes[1].imshow(heat,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2)
    axes[1].set_xticks(range(len(FEATURES)),FEATURES,rotation=65,ha='right')
    axes[1].set_yticks(range(chosen),[f'C{c}' for c in range(chosen)])
    axes[1].set_title('Profile mean relative to population (SD units)')
    show_figure(payload,fig,'Original-unit scatter and relative profile heatmap for the selected customer segments.')
    for c,name in personas.items():
        row=profile.loc[c]
        paragraph(payload,f'Cluster {c}, {name}: n={int(row.Customers)}, mean income {row.Income:.2f}, '
            f'mean spending {row.TotalSpending:.2f}, mean age {row.Age:.1f}, '
            f'children/teens {row.TotalChildren:.2f}, and purchases {row.TotalPurchases:.2f}. '
            'Use these observed profiles to formulate and test differentiated offers, not to infer individual preferences.')
    associations=pd.DataFrame([external_association(data,labels,feature) for feature in ['Education','Complain']])
    p=associations['Permutation p'].to_numpy(); order=np.argsort(p)
    adjusted=np.empty(2);adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.array([2,1])))
    associations['Holm p']=adjusted
    show_table(payload,associations[['Attribute','Chi-square','df','Asymptotic p','Cramers V','Min expected','Cells expected <5']],
        'Association of external attributes with clusters: chi-square statistics and effect sizes.')
    show_table(payload,associations[['Attribute','Permutation p','Holm p']],
        'Sparse-cell safeguard: 4,999 label permutations and Holm correction across the two external-attribute tests.')
    for _,row in associations.iterrows():
        paragraph(payload,f'{row.Attribute}: chi-square={row["Chi-square"]:.3f}, df={int(row.df)}, '
            f'Cramers V={row["Cramers V"]:.3f}, Holm-adjusted permutation p={row["Holm p"]:.4f}. '
            f'The association {"passes" if row["Holm p"]<.05 else "does not pass"} the exploratory 5% threshold. '
            'The magnitude of V matters alongside significance; rare complaint events require caution.')
    paragraph(payload,'Education and Complain were not used to construct the clusters, so these tests assess '
        'external associations. Tests on Income, spending or another clustering feature would be circular: '
        'the optimization deliberately creates differences in those variables, so small p-values would not '
        'independently validate the segments. The current tests remain exploratory because profiles and '
        'the number of segments are data-dependent; independent replication is needed for confirmatory claims.')
    payload['selected_k']=chosen
    payload['verification']=verification.to_dict(orient='records')
    payload['clean_rows']=len(data)
    return payload


def clustering_scores(X,labels):
    labels=np.asarray(labels)
    mask=labels!=-1
    selected=X[mask]; clusters=np.unique(labels[mask])
    valid=1<len(clusters)<len(selected)
    return {'Clusters':len(clusters),'Scored rows':int(mask.sum()),'Noise':int((~mask).sum()),
        'Noise %':float(100*(~mask).mean()),
        'Silhouette':silhouette_score(selected,labels[mask]) if valid else np.nan,
        'Davies-Bouldin':davies_bouldin_score(selected,labels[mask]) if valid else np.nan,
        'Calinski-Harabasz':calinski_harabasz_score(selected,labels[mask]) if valid else np.nan}


def group_sizes(labels):
    labels = np.asarray(labels)
    return [int(np.sum(labels == label)) for label in np.unique(labels) if label != -1]


def best_full_coverage(frame):
    """Rank only methods evaluated on every row; report DBSCAN separately."""
    eligible = frame[(frame.Algorithm != 'DBSCAN') & (frame.Noise == 0) & frame.Silhouette.notna()]
    if eligible.empty:
        raise ValueError('No valid full-coverage partition is available')
    tied = eligible[np.isclose(eligible.Silhouette, eligible.Silhouette.max(), atol=1e-12, rtol=0)]
    priority = {'K-Means': 0, 'average': 1, 'ward': 2, 'complete': 3, 'single': 4}
    ordered = tied.assign(_priority=tied.Algorithm.map(priority).fillna(99)).sort_values('_priority', kind='stable')
    return ordered.iloc[0].drop(labels='_priority'), ordered.Algorithm.tolist()


def knee_distance(X,min_samples):
    values=np.sort(NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:,-1])
    horizontal=np.linspace(0,1,len(values))
    normalized=(values-values[0])/max(values[-1]-values[0],1e-12)
    deviation=horizontal-normalized
    index=int(np.argmax(deviation[1:-1]))+1
    return float(values[index]),values,index


def run_part3():
    payload={'blocks':[]}
    heading(payload,'Task 3: Comparing clustering algorithms')
    paragraph(payload,'Four two-dimensional datasets are analyzed separately. Each dataset is centered and '
        'divided by a single common scale sqrt(mean of the two coordinate variances). This changes only '
        'distance units, preserving angles, anisotropy and all relative Euclidean distances. '
        'Per-coordinate standardization is deliberately avoided because it would alter the shape of Skewed. '
        'Scatter plots use original coordinates with equal aspect ratios. There are no supplied ground-truth labels.')
    paragraph(payload,'K-Means and each agglomerative linkage independently choose k from 2 through 10 by '
        'maximum exact silhouette, breaking ties toward smaller k. K-Means uses k-means++ and twenty '
        f'restarts, seed {SEED}. Single, complete, average and Ward linkage all use Euclidean distance. '
        'DBSCAN uses min_samples=5 (2d+1 for d=2), a modest local-density requirement in two dimensions. '
        'Its epsilon is the knee of the sorted five-neighbor distance curve, found by maximum distance '
        'below the endpoint chord after normalization. The query itself counts as one of the five points, '
        'matching DBSCAN. Epsilon sensitivity is shown rather than optimizing away inconvenient noise.')
    paragraph(payload,'The best full-coverage method is selected separately from DBSCAN: only valid '
        'non-DBSCAN partitions covering every row compete in that ranking. Numerical silhouette ties '
        'within 1e-12 use the stated preference K-Means, average, Ward, complete, then single. '
        'DBSCAN is described by its retained-population score and coverage, never declared the overall '
        'winner by comparing different scored populations. No ad hoc coverage-adjusted index is invented. '
        'Content hashes identify the supplied synthetic datasets. Their scatter descriptions require a fresh '
        'review if those files change. Parameters, counts, subgroup sizes and recommendations are generated '
        'from the fitted results, including when random seeds change.')
    all_rows=[]; diagnostics=[]; results={}
    for name, (filename, expected_hash) in REVIEWED_GEOMETRY.items():
        heading(payload,name,3)
        dataset_path = ROOT / 'data/synthetic' / filename
        if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'{name} input changed: review its scatter-geometry description before rerunning')
        original=pd.read_csv(dataset_path).to_numpy(float)
        scale=float(np.sqrt(np.mean(np.var(original,axis=0))))
        X=(original-original.mean(axis=0))/scale
        choices={}; search_rows=[]; inertia=[]
        for algorithm in ['K-Means','single','complete','average','ward']:
            candidates=[]
            for k in range(2,11):
                if algorithm=='K-Means':
                    fitted=KMeans(n_clusters=k,n_init=20,random_state=SEED,tol=1e-6).fit(X)
                    labels=fitted.labels_; inertia.append((k,fitted.inertia_))
                else:
                    labels=AgglomerativeClustering(n_clusters=k,linkage=algorithm,metric='euclidean').fit_predict(X)
                silhouette=silhouette_score(X,labels)
                candidates.append((silhouette,-k,labels))
                search_rows.append({'Algorithm':algorithm,'k':k,'Silhouette':silhouette})
            score,minus_k,labels=max(candidates,key=lambda a:(a[0],a[1]))
            choices[algorithm]=(labels,-minus_k)
        eps,distances,knee=knee_distance(X,5)
        db_labels=DBSCAN(eps=eps,min_samples=5).fit_predict(X)
        choices['DBSCAN']=(db_labels,None)
        sensitivity=[]
        for multiplier in [.8,.9,1.,1.1,1.2]:
            labels=DBSCAN(eps=eps*multiplier,min_samples=5).fit_predict(X)
            scores=clustering_scores(X,labels)
            sensitivity.append({'Epsilon factor':multiplier,'Eps (scaled)':eps*multiplier,
                'Clusters':scores['Clusters'],'Noise %':scores['Noise %'],'Silhouette':scores['Silhouette']})
        for algorithm,(labels,k) in choices.items():
            all_rows.append({'Dataset':name,'Algorithm':algorithm,**clustering_scores(X,labels)})
            diagnostics.append({'Dataset':name,'Algorithm':algorithm,'k':k if k else '--',
                'Eps scaled':eps if algorithm=='DBSCAN' else '--',
                'Eps original':eps*scale if algorithm=='DBSCAN' else '--',
                'Min samples':5 if algorithm=='DBSCAN' else '--'})
        fig,axes=plt.subplots(2,4,figsize=(13,6.5))
        axes=axes.ravel()
        panels=[('Raw data',None)]+[(a,v[0]) for a,v in choices.items()]
        for ax,(title,labels) in zip(axes,panels):
            if labels is None:ax.scatter(original[:,0],original[:,1],s=8,color='#376e8c')
            else:
                for c in np.unique(labels):
                    mask=labels==c
                    ax.scatter(original[mask,0],original[mask,1],s=8,
                               color='gray' if c==-1 else plt.cm.tab10(int(c)%10),
                               alpha=.65,label='Noise' if c==-1 else str(c))
            ax.set(title=title,xlabel='x1',ylabel='x2',aspect='equal')
        axes[-1].plot(np.arange(1,len(distances)+1),distances,color='#376e8c')
        axes[-1].axhline(eps,color='#b4653b',ls='--',label=f'eps={eps:.3f}')
        axes[-1].axvline(knee+1,color='gray',ls=':')
        axes[-1].set(title='Five-neighbor distance',xlabel='Sorted row rank',ylabel='Distance (scaled)')
        axes[-1].legend(fontsize=8)
        show_figure(payload,fig,f'{name}: original data and every selected clustering. DBSCAN noise is gray; all scatter plots have equal axes.')
        parameter=pd.DataFrame([r for r in diagnostics if r['Dataset']==name]).drop(columns='Dataset')
        show_table(payload,parameter,f'{name}: selected algorithm parameters. All distances are Euclidean.')
        sizes=[]
        for algorithm,(labels,_) in choices.items():
            sizes_for_method=group_sizes(labels)
            sizes.append({'Algorithm':algorithm,'Cluster sizes (noise excluded)':', '.join(map(str,sizes_for_method))})
        show_table(payload,pd.DataFrame(sizes),f'{name}: cluster-size diagnostics expose tiny or highly imbalanced groups.')
        show_table(payload,pd.DataFrame(sensitivity),f'{name}: DBSCAN epsilon sensitivity around the five-neighbor knee.')
        search=pd.DataFrame(search_rows)
        fig,axes=plt.subplots(1,2,figsize=(10,3.7))
        axes[0].plot([a for a,b in inertia],[b for a,b in inertia],'o-')
        axes[0].set(xlabel='k',ylabel='K-Means inertia',title=f'{name}: elbow')
        for algorithm,g in search.groupby('Algorithm',sort=False):
            axes[1].plot(g.k,g.Silhouette,'o-',label=algorithm,markersize=3)
        axes[1].set(xlabel='k',ylabel='Silhouette',title=f'{name}: selection curves')
        axes[1].legend(fontsize=8)
        show_figure(payload,fig,f'{name}: k selection by silhouette, with the K-Means elbow as an additional diagnostic.')
        results[name]={'X':X,'original':original,'choices':choices,'search':search,'scale':scale}
        db=clustering_scores(X,db_labels)
        if name=='Compact':
            text='The raw plot shows five small, well-separated groups of comparable spread. '
            text+='K-Means and Ward match their compact geometry; density clustering can also recover separated groups without specifying k. '
            text+='Single linkage can be sensitive to stray bridging observations, although separation makes this dataset comparatively easy.'
        elif name=='Well-separated':
            text='Three broad spatial groups are apparent, with less clean boundary separation than Compact. '
            text+='Centroid and Ward methods favor these approximately compact groups; a global DBSCAN radius may connect marginal bridge points or mark boundary customers as noise. '
            text+='A higher conditional silhouette after removing those points does not automatically make DBSCAN the best full-population partition.'
        elif name=='Skewed':
            text='The raw plot has one large vertically elongated concentration and two much smaller groups near its lower sides. '
            text+='K-Means can cut the elongated group to reduce squared error; Ward also favors compact, similarly sized groups. '
            text+='Single linkage follows connectivity but can chain groups through a sparse bridge. Complete linkage is constrained by extreme within-cluster distances, '
            text+='and average linkage provides an intermediate compromise. DBSCAN handles non-spherical shapes, but one global density threshold struggles with unequal group densities.'
        else:
            text='The raw plot suggests five local concentrations nested inside roughly three broader spatial groups. '
            text+='Different k choices can legitimately represent different resolutions. A silhouette maximum at a coarse resolution can merge close but meaningful subgroups. '
            text+='The dendrogram below exposes this hierarchy. K-Means and Ward favor compact partitions; single linkage tends to merge the nearest subgroups first, '
            text+='while a DBSCAN radius large enough for sparser points can merge nearby dense subclusters.'
        kchoices=', '.join(f'{a} k={v[1]}' for a,v in choices.items() if a!='DBSCAN')
        paragraph(payload,text+f' Measured choices: {kchoices}; DBSCAN has {db["Clusters"]} clusters, '
            f'{db["Noise"]} noise points ({db["Noise %"]:.2f}%), epsilon={eps:.4f} in scaled units '
            f'({eps*scale:.4f} in original units).')
        print(f'{name}: all algorithms completed.',flush=True)
    scores=pd.DataFrame(all_rows)
    heading(payload,'Complete algorithm comparison',3)
    for dataset in REVIEWED_GEOMETRY:
        table=scores[scores.Dataset==dataset].drop(columns='Dataset')
        show_table(payload,table,f'{dataset}: all three validity indices, scored population and DBSCAN noise coverage. Undefined means fewer than two scored clusters.')
        winner,ties=best_full_coverage(table)
        density_row=table[table.Algorithm=='DBSCAN'].iloc[0]
        tie_note=f' Numerical silhouette ties: {", ".join(ties)}.' if len(ties)>1 else ''
        paragraph(payload,f'For full-coverage segmentation, the best algorithm on {dataset} is '
            f'{winner.Algorithm} with k={int(winner.Clusters)} and silhouette={winner.Silhouette:.4f}.'
            + tie_note + f' DBSCAN separately has retained-point silhouette={formatted(density_row.Silhouette)} '
            f'at {100-density_row["Noise %"]:.2f}% coverage ({int(density_row["Noise"])} excluded rows); '
            'this score is not ranked against a different evaluation population. These internal '
            'diagnostics do not establish ground-truth cluster recovery.')
    heading(payload,'Hierarchical structure and linkage comparison',3)
    original=results['Subclusters']['original']
    X=results['Subclusters']['X']
    fig,axes=plt.subplots(2,2,figsize=(11,6.8))
    for ax,method in zip(axes.ravel(),['single','complete','average','ward']):
        tree=linkage(X,method=method,metric='euclidean')
        dendrogram(tree,truncate_mode='lastp',p=18,ax=ax,show_leaf_counts=True)
        ax.set(title=method,xlabel='Truncated groups (leaf counts)',ylabel='Merge distance (scaled)')
    show_figure(payload,fig,'Subclusters dendrograms: single, complete, average and Ward linkage. Truncation shows the final 18 groups; trees use all observations.')
    paragraph(payload,'Single linkage uses the nearest pair and risks chaining. Complete linkage uses the '
        'farthest pair and favors small diameters but is sensitive to extremes. Average linkage averages '
        'cross-cluster distances. Ward minimizes the increase in within-cluster sum of squares and assumes '
        'Euclidean geometry. Linkage heights use different criteria and should not be numerically compared '
        'as if they were the same objective across panels.')
    heading(payload,'Resolution and practical algorithm choices',3)
    coarse=results['Subclusters']['choices']['K-Means'][0]
    fine=KMeans(n_clusters=5,n_init=20,random_state=SEED,tol=1e-6).fit_predict(results['Subclusters']['X'])
    density=results['Subclusters']['choices']['DBSCAN'][0]
    fine_k = len(np.unique(fine))
    coarse_k = len(np.unique(coarse))
    density_k = len(group_sizes(density))
    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    for ax,(title,labels) in zip(axes,[(f'Selected K-Means: k={coarse_k}',coarse),
                                      (f'Finer K-Means: k={fine_k}',fine),
                                      (f'DBSCAN: {density_k} counted groups',density)]):
        for c in np.unique(labels):
            mask=labels==c
            ax.scatter(original[mask,0],original[mask,1],s=10,
                       color='gray' if c==-1 else plt.cm.tab10(int(c)%10),alpha=.7)
        ax.set(title=title,xlabel='x1',ylabel='x2',aspect='equal')
    show_figure(payload,fig,'Subclusters resolution check. A reported cluster count alone does not establish recovery of the local concentrations.')
    fine_sizes=group_sizes(fine)
    density_sizes=group_sizes(density)
    fragmentation=(bool(density_sizes) and min(density_sizes)<.25*min(fine_sizes)
                   and max(density_sizes)>1.5*np.median(fine_sizes))
    density_interpretation=('Compared with the finer centroid groups, the density result includes '
        'both an oversized combined group and an undersized fragment. ' if fragmentation else
        'Cluster counts alone cannot establish one-to-one recovery of local groups. ')
    paragraph(payload,f'On Subclusters, the selected k={coarse_k} centroid partition has silhouette '
        f'{silhouette_score(results["Subclusters"]["X"],coarse):.4f}; the finer k={fine_k} partition has '
        f'{silhouette_score(results["Subclusters"]["X"],fine):.4f}. The finer partition has group sizes '
        f'{", ".join(map(str,fine_sizes))}. DBSCAN counts {density_k} groups with retained sizes '
        f'{", ".join(map(str,density_sizes))}. ' + density_interpretation +
        'The finer resolution is an explicit alternative motivated by the reviewed raw geometry, '
        'not a replacement for the silhouette-based selection rule.')
    recommendation_rows=[]
    for dataset in REVIEWED_GEOMETRY:
        table=scores[scores.Dataset==dataset]
        winner,ties=best_full_coverage(table)
        db_row=table[table.Algorithm=='DBSCAN'].iloc[0]
        recommendation_rows.append({'Dataset':dataset,'Best full-coverage method':winner.Algorithm,
            'k':int(winner.Clusters),'Full-data silhouette':winner.Silhouette,
            'Other numerical ties':', '.join(ties[1:]) if len(ties)>1 else 'None'})
        reasons={
            'Compact':'its compact, well-separated groups suit centroid-based partitions, while this method retains every row',
            'Well-separated':'it achieves the strongest full-population separation of the broad groups without rejecting boundary observations',
            'Skewed':'it has the highest full-coverage silhouette on this anisotropic dataset; group sizes and the scatter plot must also be checked for cuts through the elongated central cloud',
            'Subclusters':'it provides the best-scoring coarse full-coverage partition; the reviewed finer resolution is useful when separate local groups require distinct actions'}
        paragraph(payload,f'Best algorithm for {dataset}, under the full-coverage silhouette objective: '
            f'{winner.Algorithm} (k={int(winner.Clusters)}), because {reasons[dataset]}. '
            f'Its silhouette is {winner.Silhouette:.4f}; DBSCAN is a separate density-based option '
            f'with {100-db_row["Noise %"]:.2f}% coverage, not an overall winner based on a conditional score.')
    recommendation=pd.DataFrame(recommendation_rows)
    show_table(payload,recommendation,'Explicit best full-coverage algorithm per dataset. Numerical ties are disclosed; DBSCAN is evaluated separately by retained score and coverage.')
    db_comparison=scores[scores.Algorithm=='DBSCAN'][['Dataset','Clusters','Scored rows','Noise','Noise %','Silhouette']].copy()
    show_table(payload,db_comparison,'DBSCAN population and conditional silhouette, presented separately from the full-coverage ranking.')
    single_sizes=group_sizes(results['Skewed']['choices']['single'][0])
    average_sizes=group_sizes(results['Skewed']['choices']['average'][0])
    skew_density=results['Skewed']['choices']['DBSCAN'][0]
    skew_density_sizes=group_sizes(skew_density)
    skew_noise=int(np.sum(skew_density==-1))
    single_note=(f'The single-linkage optimum isolates one observation from {max(single_sizes)} others; '
        'its silhouette does not make that a useful segmentation. ' if len(single_sizes)==2 and min(single_sizes)==1
        else f'Single linkage returns sizes {", ".join(map(str,single_sizes))}; inspect them for chaining or tiny groups. ')
    paragraph(payload,'For Skewed, '+single_note+
        f'Average linkage gives groups of {", ".join(map(str,average_sizes))} with full coverage. '
        f'DBSCAN gives {", ".join(map(str,skew_density_sizes))} retained points per cluster '
        f'and rejects {skew_noise}. This makes the density-versus-coverage tradeoff concrete. '
        'Inspect centroid and Ward partitions for cuts through the long central cloud rather than '
        'accepting them simply because their within-cluster sum of squares is small.')
    paragraph(payload,'Silhouette is larger when within-cluster distances are small relative to the nearest '
        'alternative cluster; it ranges from -1 to 1. Davies-Bouldin is smaller when centroid separation '
        'is large relative to cluster scatter. Calinski-Harabasz is larger for stronger between/within '
        'dispersion. These are internal compactness-based summaries and can disagree. '
        'The sum of intra-cluster distances cannot fairly compare different k: adding clusters mechanically '
        'reduces it, reaching zero for singleton clusters. It also omits DBSCAN noise unless handled explicitly. '
        'Silhouette can favor a convex but substantively incorrect split of an elongated group or favor '
        'merging nearby genuine subgroups into a well-separated coarse partition.')
    paragraph(payload,'All DBSCAN indices exclude label -1, and the denominator for the reported noise '
        'percentage is the original dataset size. Dropping boundary and isolated points can inflate '
        'silhouette and improve the other indices by evaluating only an easier subset. Therefore an '
        'algorithm with higher conditional scores and heavy rejection is not necessarily superior for '
        'segmenting every customer. Undefined scores are reported rather than assigned a misleading zero. '
        'The synthetic datasets have no ground-truth labels for measuring cluster recovery.')
    heading(payload,'Power BI versus Python and overall conclusions',3)
    paragraph(payload,'Power BI is useful for business users who need linked filters, slicers, reusable '
        'DAX measures and a visual record of Power Query transformations. Python makes the from-scratch '
        'algorithm, random seeds, restart comparisons, stability tests and statistical checks explicit '
        'and reproducible. Its notebook figures are static unless interactivity is deliberately added. '
        'Power Query transformations are refresh-time operations, whereas DAX measures respond to report '
        'filter context. Both the native Power BI report and the Python analyses have now been executed. '
        'The supplied PBIX contains the imported data, and its three-page PDF export provides static '
        'evidence. The PhD/75k+ filter test gives 83 customers consistently across report pages.')
    paragraph(payload,'Cleaned customer data support a small, interpretable segmentation based on economic '
        'activity, household composition and engagement. Such segments are descriptions rather than '
        'predictions of campaign response. Across the synthetic geometries, compact groups suit K-Means '
        'and Ward, hierarchical substructure requires a business resolution choice, and elongated or '
        'unequal-density groups expose the assumptions of centroid and density approaches. '
        'Choose a clustering for the operational question and coverage requirement, not an index alone.')
    payload['score_rows']=scores.to_dict(orient='records')
    payload['recommendations']=recommendation.to_dict(orient='records')
    payload['dbscan_comparison']=db_comparison.to_dict(orient='records')
    return payload
