"""Statistics and leakage-aware response modeling for Assignment 4, Section 3.

Library random forests are explicitly permitted for this section. No estimator,
scaler, probability model, or calibration object is saved.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm, chi2_contingency, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve,
                             auc, brier_score_loss)

ROOT = Path(__file__).resolve().parent.parent
SEED = 38
COST = 3.0
REVENUE = 11.0
BREAK_EVEN = COST / REVENUE
SPEND = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts',
         'MntSweetProducts', 'MntGoldProds']
LOG_NUMERIC = ['Income'] + SPEND
OTHER_NUMERIC = ['Recency', 'TotalPurchases', 'NumCatalogPurchases', 'NumDealsPurchases',
                 'NumWebVisitsMonth', 'TotalChildren', 'Customer_Tenure_Days', 'Complain']
NOMINAL = ['Education']
MODEL_FEATURES = LOG_NUMERIC + OTHER_NUMERIC + NOMINAL
HISTORY = [f'AcceptedCmp{i}' for i in range(1, 6)]
DASHBOARD_RESPONSE_RATE = 'Campaign Response Rate'
VERIFIED_VERSIONS = {'numpy':'2.2.6', 'pandas':'2.3.3', 'scipy':'1.15.3', 'scikit-learn':'1.7.2'}


def verified_environment():
    """Report the reference package versions and warn if this run uses a different stack."""
    from importlib.metadata import version
    rows = [{'Package':name, 'Reference':expected, 'Installed':version(name)}
            for name,expected in VERIFIED_VERSIONS.items()]
    mismatches = [row for row in rows if row['Reference'] != row['Installed']]
    if mismatches:
        details = ', '.join(
            f'{row["Package"]} {row["Installed"]} (reference {row["Reference"]})' for row in mismatches
        )
        warnings.warn(
            f'Package versions differ from the reference run: {details}. '
            'Results may differ. Install requirements-python.txt to reproduce the reference environment.',
            RuntimeWarning,
            stacklevel=2,
        )
    return pd.DataFrame(rows)


def wilson_interval(successes, total, confidence=.95):
    if total < 1 or successes < 0 or successes > total or not 0 < confidence < 1:
        raise ValueError('Require 0 <= successes <= positive total')
    z = norm.ppf((1 + confidence) / 2)
    p = successes / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total))/denominator
    radius = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total))/denominator
    low = 0.0 if successes == 0 else float(max(0,center-radius))
    high = 1.0 if successes == total else float(min(1,center+radius))
    return low, high


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    if not np.isfinite(pvalues).all() or np.any((pvalues < 0) | (pvalues > 1)):
        raise ValueError('Expected finite probabilities')
    order = np.argsort(pvalues, kind='stable')
    result = np.empty(len(pvalues))
    result[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * np.arange(len(pvalues), 0, -1)))
    return result


def categorical_test(values, response, permutations=9999):
    codes, categories = pd.factorize(values, sort=False)
    y = np.asarray(response, dtype=int)
    if (codes < 0).any() or set(np.unique(y)) != {0, 1} or len(categories) < 2:
        raise ValueError('Expected nonmissing categories and both response classes')
    table = np.bincount(codes*2+y, minlength=len(categories)*2).reshape(-1, 2)
    statistic, p, df, expected = chi2_contingency(table, correction=False)
    v = np.sqrt(statistic / table.sum())  # min(r-1, 2-1) = 1
    sparse = bool((expected < 5).any())
    permutation_p = np.nan
    if sparse:
        rng = np.random.default_rng(SEED)
        exceed = 0
        for _ in range(permutations):
            shuffled = rng.permutation(y)
            counts = np.bincount(codes*2+shuffled, minlength=table.size).reshape(table.shape)
            exceed += np.sum((counts-expected)**2/expected) >= statistic-1e-12
        permutation_p = (exceed+1)/(permutations+1)
    return {'Test': 'Chi-square', 'Statistic': float(statistic), 'df': int(df),
            'Asymptotic p': float(p), 'Permutation p': float(permutation_p),
            'p used': float(permutation_p if sparse else p), 'Effect': float(v),
            'Effect type': 'Cramers V', 'Min expected': float(expected.min())}


def numerical_test(values, response):
    values = np.asarray(values, dtype=float)
    y = np.asarray(response)
    yes, no = values[y == 1], values[y == 0]
    statistic, p = mannwhitneyu(yes, no, alternative='two-sided', method='asymptotic')
    effect = 2*statistic/(len(yes)*len(no))-1
    return {'Test': 'Mann-Whitney U', 'Statistic': float(statistic), 'df': np.nan,
            'Asymptotic p': float(p), 'Permutation p': np.nan, 'p used': float(p),
            'Effect': float(effect), 'Effect type': 'Rank-biserial', 'Min expected': np.nan,
            'Responder median': float(np.median(yes)), 'Nonresponder median': float(np.median(no))}


def predictor_frame(data):
    frame = data[MODEL_FEATURES].copy()
    # Undo the Section 2 global median ONLY for model input. Each model fold
    # learns its own imputation; the supplied cleaned CSV remains unchanged.
    frame.loc[data.Income_Imputed.astype(bool), 'Income'] = np.nan
    return frame


def profile_groups(frame):
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return pd.factorize(hashes, sort=False)[0]


def grouped_splits(frame, response, groups, seed):
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(frame, response, groups))
    for train, valid in splits:
        assert not set(np.asarray(groups)[train]) & set(np.asarray(groups)[valid])
        assert len(np.unique(np.asarray(response)[train])) == len(np.unique(np.asarray(response)[valid])) == 2
    return splits


def response_splits(frame, response, groups, seed, mode):
    if mode == 'grouped':
        return grouped_splits(frame, response, groups, seed)
    if mode != 'stratified':
        raise ValueError('CV mode must be grouped or stratified')
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(frame, response))


def log_predictors_only(values):
    """Log imputed predictor values; preserve appended binary missingness flags."""
    result = np.asarray(values, dtype=float).copy()
    if result.ndim != 2 or result.shape[1] < len(LOG_NUMERIC):
        raise ValueError('Expected numeric predictors followed by optional missingness indicators')
    if np.any(result[:, :len(LOG_NUMERIC)] < 0):
        raise ValueError('Log predictors must be nonnegative')
    result[:, :len(LOG_NUMERIC)] = np.log1p(result[:, :len(LOG_NUMERIC)])
    return result


def response_pipeline(name, seed, include_dashboard_rate=False, include_history=False):
    numeric = OTHER_NUMERIC + (HISTORY if include_history else [])
    if include_dashboard_rate:
        numeric = numeric + [DASHBOARD_RESPONSE_RATE]
    # RF is invariant to monotone transforms but shares the same fold-local
    # imputation/log design. Scaling is used only for logistic regression.
    scale = StandardScaler() if name == 'Logistic regression' else 'passthrough'
    prep = ColumnTransformer([
        ('log_numeric', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
             ('log1p', FunctionTransformer(log_predictors_only)), ('scale', scale)]), LOG_NUMERIC),
        ('other_numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
             ('scale', StandardScaler() if name == 'Logistic regression' else 'passthrough')]), numeric),
        ('nominal', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
             ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), NOMINAL)
    ], remainder='drop')
    if name == 'Logistic regression':
        estimator = LogisticRegression(C=1.0, max_iter=2000, class_weight=None, random_state=seed)
    elif name == 'Random forest':
        estimator = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5,
            max_features='sqrt', class_weight=None, n_jobs=1, random_state=seed)
    else:
        raise ValueError('Unknown response model')
    return Pipeline([('preprocessing', prep), ('classifier', estimator)])


def fit_predict(name, frame_train, y_train, frame_valid, seed, **options):
    model = response_pipeline(name, seed, **options).fit(frame_train, y_train)
    assert np.array_equal(model.classes_, np.array([0, 1]))
    return model.predict_proba(frame_valid)[:, 1]


def fit_sigmoid(raw_oof, response):
    scores = logit(np.clip(np.asarray(raw_oof), 1e-6, 1-1e-6)).reshape(-1, 1)
    return LogisticRegression(C=1e6, max_iter=1000, solver='lbfgs').fit(scores, response)


def calibrated_probabilities(calibrator, raw):
    scores = logit(np.clip(np.asarray(raw), 1e-6, 1-1e-6)).reshape(-1, 1)
    return calibrator.predict_proba(scores)[:, 1]


def probability_metrics(y, probability):
    precision, recall, _ = precision_recall_curve(y, probability)
    return {'ROC-AUC': float(roc_auc_score(y, probability)),
            'PR-AP': float(average_precision_score(y, probability)),
            'PR trapezoid': float(auc(recall, precision)),
            'Brier': float(brier_score_loss(y, probability))}


def threshold_optimum(probability, response):
    """Empirical profit maximum at whole tied-score blocks; ties favor fewer contacts."""
    p, y = np.asarray(probability), np.asarray(response)
    if (p.ndim != 1 or y.shape != p.shape or not len(p) or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1)) or not set(np.unique(y)).issubset({0,1})):
        raise ValueError('Expected nonempty finite probabilities in [0,1] and matching binary outcomes')
    order = np.argsort(-p, kind='stable')
    sorted_p, sorted_y = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_p) != 0)+1, len(p)]
    contacts = np.r_[0, ends]
    gains = np.r_[0.0, np.cumsum(REVENUE*sorted_y-COST)[ends-1]]
    best = int(np.argmax(gains))
    threshold = float('inf') if contacts[best] == 0 else float(sorted_p[contacts[best]-1])
    assert int(np.sum(p >= threshold)) == int(contacts[best])
    return {'threshold': threshold, 'contacts': int(contacts[best]), 'profit': float(gains[best])}


def nested_response_predictions(data, clusters, cv_mode='grouped'):
    """Five outer/inner folds under the requested grouped or row-wise protocol.

    Calibration and model/threshold choices use outer-training labels only.
    Full OOF curve threshold optimization is performed separately as descriptive.
    """
    frame = predictor_frame(data)
    y = data.Response.to_numpy(int)
    clusters = np.asarray(clusters)
    # Reproduce SUM(Response) / COUNTROWS(Marketing) at the dashboard's ID filter context.
    # This feature intentionally uses outcome data and belongs only to the leakage diagnostic.
    response_by_id = data.groupby('ID')['Response']
    dashboard_rate = response_by_id.transform('sum') / response_by_id.transform('size')
    leak_frame = frame.assign(**{DASHBOARD_RESPONSE_RATE: dashboard_rate})
    groups = profile_groups(frame)
    outer = response_splits(frame, y, groups, SEED, cv_mode)
    names = ['Logistic regression', 'Random forest']
    probability = {name: np.full(len(y), np.nan) for name in names}
    raw_probability = {name: np.full(len(y), np.nan) for name in names}
    chosen_probability = np.full(len(y), np.nan)
    chosen_contact = np.zeros(len(y), dtype=bool)
    tuned_contact = np.zeros(len(y), dtype=bool)
    best_segment_contact = np.zeros(len(y), dtype=bool)
    profitable_segment_contact = np.zeros(len(y), dtype=bool)
    leaked_probability = np.full(len(y), np.nan)
    historical_probability = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    records, selection, calibration_records, overlap_records = [], [], [], []
    for fold, (train, valid) in enumerate(outer):
        fold_id[valid] = fold
        inner = response_splits(frame.iloc[train], y[train], groups[train], SEED+100*(fold+1), cv_mode)
        overlap_records.append({'CV mode':cv_mode, 'Fold':fold+1,
            'Overlapping predictor groups':len(set(groups[train]) & set(groups[valid]))})
        training_probabilities, inner_scores = {}, {}
        for name in names:
            raw_inner = np.full(len(train), np.nan)
            for inner_fold, (inner_train, inner_valid) in enumerate(inner):
                raw_inner[inner_valid] = fit_predict(name, frame.iloc[train[inner_train]], y[train[inner_train]],
                    frame.iloc[train[inner_valid]], SEED+1000*fold+inner_fold)
            assert np.isfinite(raw_inner).all()
            calibrator = fit_sigmoid(raw_inner, y[train])
            training_probabilities[name] = calibrated_probabilities(calibrator, raw_inner)
            inner_scores[name] = average_precision_score(y[train], training_probabilities[name])
            raw = fit_predict(name, frame.iloc[train], y[train], frame.iloc[valid], SEED+fold)
            raw_probability[name][valid] = raw
            probability[name][valid] = calibrated_probabilities(calibrator, raw)
            records.append({'Fold': fold+1, 'Model': name, 'Validation rows': len(valid),
                'Validation response rate': float(y[valid].mean()), **probability_metrics(y[valid], probability[name][valid])})
            calibration_records.append({'Fold':fold+1,'Model':name,
                'Sigmoid slope':float(calibrator.coef_[0,0]),'Sigmoid intercept':float(calibrator.intercept_[0])})
        chosen = max(names, key=lambda name: (inner_scores[name], name == 'Logistic regression'))
        tuned = threshold_optimum(training_probabilities[chosen], y[train])
        chosen_probability[valid] = probability[chosen][valid]
        chosen_contact[valid] = chosen_probability[valid] > BREAK_EVEN
        tuned_contact[valid] = chosen_probability[valid] >= tuned['threshold']
        training_segments = (
            pd.DataFrame({'Cluster': clusters[train], 'Response': y[train]})
            .groupby('Cluster', sort=True)['Response'].agg(['size', 'sum'])
        )
        segment_profit = REVENUE * training_segments['sum'] - COST * training_segments['size']
        best_segment = segment_profit.idxmax()  # Ties go to the lowest cluster ID.
        best_segment_contact[valid] = clusters[valid] == best_segment
        profitable_segment_contact[valid] = np.isin(clusters[valid], segment_profit[segment_profit > 0].index)
        leaked_probability[valid] = fit_predict('Logistic regression', leak_frame.iloc[train], y[train],
            leak_frame.iloc[valid], SEED+fold, include_dashboard_rate=True)
        history_frame = frame.join(data[HISTORY])
        historical_probability[valid] = fit_predict('Logistic regression',history_frame.iloc[train],y[train],
            history_frame.iloc[valid],SEED+fold,include_history=True)
        selection.append({'Fold':fold+1,'Selected model':chosen,'Best segment':best_segment,
            'Inner LR AP':float(inner_scores[names[0]]),
            'Inner RF AP':float(inner_scores[names[1]]),'Training tuned threshold':tuned['threshold'],
            'Training tuned profit':tuned['profit'],'Held-out contacts p*':int(chosen_contact[valid].sum()),
            'Held-out profit p*':float(np.sum(chosen_contact[valid]*(REVENUE*y[valid]-COST))),
            'Held-out tuned contacts':int(tuned_contact[valid].sum()),
            'Held-out tuned profit':float(np.sum(tuned_contact[valid]*(REVENUE*y[valid]-COST)))})
        print(f'{cv_mode} outer fold {fold+1}/5 finished; selected {chosen}.', flush=True)
    assert np.all(fold_id >= 0) and np.isfinite(chosen_probability).all()
    if cv_mode == 'grouped':
        for group in np.unique(groups):
            assert len(np.unique(fold_id[groups == group])) == 1
    return {'probability':probability,'raw_probability':raw_probability,'chosen_probability':chosen_probability,
        'model_contact':chosen_contact,'tuned_contact':tuned_contact,
        'best_segment_contact':best_segment_contact,'profitable_segment_contact':profitable_segment_contact,
        'leaked_probability':leaked_probability,'historical_probability':historical_probability,
        'fold_metrics':pd.DataFrame(records),'selection':pd.DataFrame(selection),
        'calibration':pd.DataFrame(calibration_records),'fold_id':fold_id,'groups':groups,
        'cv_mode':cv_mode,'overlap':pd.DataFrame(overlap_records)}


def trial_power_plan(available, gain_mu=1.0, alpha=.05, power=.8):
    """Conservative normal/Wald planning for positive incremental profit.

    Shared binary purchase outcome: g=11*(p_t-p_c)-3. Test H0:g<=0
    against g=gain_mu, not the economically insufficient H0:p_t=p_c.
    Each Bernoulli variance is bounded by 1/4; no untreated rate is
    inferred from the all-contacted pilot. This is approximate planning.
    """
    if available < 2 or gain_mu <= 0 or not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError('Invalid sample-size planning inputs')
    z_alpha, z_power = norm.ppf(1-alpha), norm.ppf(power)
    per_arm = int(np.ceil(2*.25*REVENUE**2*(z_alpha+z_power)**2/gain_mu**2))
    treatment, control = available//2, available-available//2
    se_bound = REVENUE*np.sqrt(.25/treatment+.25/control)
    available_power = float(norm.cdf(gain_mu/se_bound-z_alpha))
    return {'Target incremental MU/contact':gain_mu,'Required per arm':per_arm,'Required total':2*per_arm,
        'Available treatment':treatment,'Available control':control,
        'Approx power with available':available_power,
        'Detectable gain MU/contact':float((z_alpha+z_power)*se_bound),
        'Alpha one-sided':alpha,'Target power':power}


def policy_metrics(name, contact, response, probability):
    contact, y, p = np.asarray(contact, bool), np.asarray(response), np.asarray(probability)
    n = int(contact.sum()); responders = int(y[contact].sum())
    return {'Policy':name,'Contacts':n,'Observed responders':responders,
        'Expected responders':float(p[contact].sum()),'Cost MU':COST*n,
        'OOF profit MU':float(REVENUE*responders-COST*n),
        'Forecast profit MU':float(REVENUE*p[contact].sum()-COST*n)}


def group_bootstrap_profit(contact, response, groups, replicates=10000):
    """Fixed-cohort-size ratio bootstrap of predictor-profile groups, not models."""
    contact, y = np.asarray(contact, bool), np.asarray(response)
    _, code = np.unique(groups, return_inverse=True)
    size = np.bincount(code)
    profit = np.bincount(code, weights=contact*(REVENUE*y-COST))
    rng = np.random.default_rng(SEED)
    samples = np.empty(replicates)
    for b in range(replicates):
        selected = rng.integers(0,len(size),len(size))
        samples[b] = len(y)*profit[selected].sum()/size[selected].sum()
    low, high = np.quantile(samples,[.025,.975])
    return float(low),float(high)
