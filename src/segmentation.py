"""Data cleaning and a from-scratch K-Means implementation for Section 2."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 38
SPEND = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts',
         'MntSweetProducts', 'MntGoldProds']
CHANNELS = ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases']
FEATURES = ['Income', 'Age', 'Recency', 'TotalSpending', 'TotalPurchases',
            'TotalChildren', 'Customer_Tenure_Days', 'NumWebVisitsMonth']
LOG_FEATURES = ['Income', 'TotalSpending', 'TotalPurchases']


def clean_marketing():
    """Mirror power-bi/clean-retail-customers.pq and retain campaign columns."""
    raw = pd.read_csv(ROOT / 'data/raw/retail-marketing.csv', sep='\t')
    data = raw.copy()
    data['Dt_Customer'] = pd.to_datetime(data.Dt_Customer, format='%d-%m-%Y', errors='raise')
    reference = data.Dt_Customer.max()
    audit = [{'step': 'Raw rows', 'affected': len(data), 'action': 'Read tab-delimited source'}]
    invalid_age = (reference.year - data.Year_Birth > 100) | (reference.year - data.Year_Birth < 18)
    audit.append({'step': 'Implausible age', 'affected': int(invalid_age.sum()),
                  'action': 'Remove ages outside 18-100 at fixed reference year'})
    data = data.loc[~invalid_age].copy()
    q1, q3 = data.Income.quantile([.25, .75])
    upper = q3 + 3 * (q3 - q1)
    invalid_income = (data.Income < 0) | (data.Income > upper)
    audit.append({'step': 'Extreme income', 'affected': int(invalid_income.sum()),
                  'action': f'Remove negative income or income > Q3+3*IQR = {upper:.2f}'})
    data = data.loc[~invalid_income].copy()
    missing_income = data.Income.isna()
    median = float(data.Income.median())
    data['Income_Imputed'] = missing_income.astype(int)
    data['Income'] = data.Income.fillna(median)
    audit.append({'step': 'Missing income', 'affected': int(missing_income.sum()),
                  'action': f'Fill with retained-row median = {median:.2f}; add Income_Imputed flag'})
    changes = data.Marital_Status.isin(['Alone', 'Absurd', 'YOLO'])
    data['Marital_Status'] = data.Marital_Status.replace({'Alone': 'Single', 'Absurd': 'Unknown', 'YOLO': 'Unknown'})
    audit.append({'step': 'Marital-status normalization', 'affected': int(changes.sum()),
                  'action': 'Alone -> Single; Absurd and YOLO -> Unknown (do not infer relationship status)'})
    data['Age'] = reference.year - data.Year_Birth
    data['Customer_Tenure_Days'] = (reference - data.Dt_Customer).dt.days
    data['TotalSpending'] = data[SPEND].sum(axis=1)
    data['TotalPurchases'] = data[CHANNELS].sum(axis=1)
    data['TotalChildren'] = data.Kidhome + data.Teenhome
    data['IncomeBand'] = pd.cut(data.Income, [-np.inf, 25000, 50000, 75000, np.inf],
                                labels=['Below 25k', '25k-50k', '50k-75k', '75k+'], right=False).astype(str)
    data['Age_Bin'] = (data.Age // 10 * 10).astype(int)
    data['Income_Bin'] = (data.Income // 10000 * 10000).astype(int)
    audit.append({'step': 'Derived columns', 'affected': len(data),
                  'action': 'Age; tenure days; total spending, purchases and children; income band; age/income bins'})
    audit.append({'step': 'Final rows', 'affected': len(data), 'action': 'No other rows dropped; campaign columns retained'})
    metadata = {'reference_date': reference.strftime('%Y-%m-%d'), 'income_upper_fence': float(upper),
                'income_median': median, 'raw_rows': len(raw), 'clean_rows': len(data)}
    return data.reset_index(drop=True), pd.DataFrame(audit), metadata


def customer_matrix(data):
    """Unsupervised population clustering, with log transforms then z scores."""
    transformed = data[FEATURES].astype(float).copy()
    transformed[LOG_FEATURES] = np.log1p(transformed[LOG_FEATURES])
    scaler = StandardScaler()
    return scaler.fit_transform(transformed), scaler


def verify_powerquery_export(csv_path):
    """Compare an actual Power Query CSV against the Python counterpart by ID.

    This verifies values; it cannot establish which application produced a file.
    No report, model, or comparison result file is saved.
    """
    expected, _, _ = clean_marketing()
    exported = pd.read_csv(csv_path)
    if set(exported.columns) != set(expected.columns):
        raise ValueError(f'Export columns differ: missing={sorted(set(expected)-set(exported))}, '
                         f'extra={sorted(set(exported)-set(expected))}')
    if len(exported) != len(expected) or exported.ID.isna().any() or not exported.ID.is_unique:
        raise ValueError('Export row count, missing IDs or duplicate IDs do not match the reference')
    exported['ID'] = pd.to_numeric(exported.ID, errors='raise')
    if set(exported.ID) != set(expected.ID):
        raise ValueError('Export contains different customer IDs')
    expected = expected.set_index('ID').sort_index()
    exported = exported.set_index('ID').sort_index()
    mismatches = []
    for column in expected:
        if column == 'Dt_Customer':
            dates = pd.Series(pd.NaT, index=exported.index, dtype='datetime64[ns]')
            for pattern in ['%Y-%m-%d', '%d/%m/%Y', '%d-%m-%Y']:
                parsed = pd.to_datetime(exported[column], format=pattern, errors='coerce')
                dates = dates.fillna(parsed)
            same = dates.eq(expected[column]).to_numpy()
        elif pd.api.types.is_numeric_dtype(expected[column]):
            values = pd.to_numeric(exported[column], errors='raise')
            same = np.isclose(values, expected[column], atol=1e-8, rtol=0, equal_nan=False)
        else:
            same = exported[column].eq(expected[column]).fillna(False).to_numpy()
        for customer_id in expected.index[~same][:10]:
            mismatches.append(f'ID={customer_id}, column={column}')
    if mismatches:
        raise ValueError('Power Query export differs from Python reference: ' + '; '.join(mismatches[:10]))
    print(f'Value parity verified for {len(expected)} IDs and {len(expected.columns)+1} columns; '
          'execution provenance must be verified separately in Power BI.')
    return {'rows': len(expected), 'columns': len(expected.columns)+1}


class ManualKMeans:
    """NumPy Lloyd iterations, D^2 k-means++, empty repair and random restarts."""
    def __init__(self, n_clusters, n_init=10, max_iter=300, tol=1e-6,
                 random_state=38, init=None):
        self.n_clusters, self.n_init = n_clusters, n_init
        self.max_iter, self.tol, self.random_state = max_iter, tol, random_state
        self.init = init

    def _initialize(self, X, rng):
        centers = [X[rng.integers(len(X))].copy()]
        closest = np.sum((X - centers[0]) ** 2, axis=1)
        for _ in range(1, self.n_clusters):
            if closest.sum() <= 0:
                raise ValueError('k cannot exceed the number of distinct observations')
            index = rng.choice(len(X), p=closest / closest.sum())
            centers.append(X[index].copy())
            closest = np.minimum(closest, np.sum((X - centers[-1]) ** 2, axis=1))
        return np.asarray(centers)

    @staticmethod
    def squared_distances(X, centers):
        # Direct differences avoid cancellation when points have large offsets.
        return np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)

    def _repair_empty(self, labels, distances):
        labels = labels.copy()
        counts = np.bincount(labels, minlength=self.n_clusters)
        residual = distances[np.arange(len(labels)), labels]
        for empty in np.flatnonzero(counts == 0):
            eligible = counts[labels] > 1
            candidates = np.where(eligible & np.isfinite(residual), residual, -np.inf)
            if not np.isfinite(candidates).any():
                raise ValueError('Cannot repair an empty cluster: no finite eligible donor point remains')
            donor = int(np.argmax(candidates))
            counts[labels[donor]] -= 1
            labels[donor] = empty
            counts[empty] += 1
            residual[donor] = -np.inf
        return labels

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        for name, value in [('n_clusters', self.n_clusters), ('n_init', self.n_init), ('max_iter', self.max_iter)]:
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError('tol must be finite and nonnegative')
        if X.ndim != 2 or not np.isfinite(X).all() or not (1 <= self.n_clusters <= len(X)):
            raise ValueError('Expected finite 2D data and 1 <= k <= n')
        if len(np.unique(X, axis=0)) < self.n_clusters:
            raise ValueError('k cannot exceed the number of distinct observations')
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init if self.init is None else 1):
            centers = self._initialize(X, rng) if self.init is None else np.asarray(self.init, dtype=float).copy()
            if centers.shape != (self.n_clusters, X.shape[1]) or not np.isfinite(centers).all():
                raise ValueError('Initial centers must be finite with shape (k, n_features)')
            previous = None
            converged = False
            for iteration in range(1, self.max_iter + 1):
                distances = self.squared_distances(X, centers)
                labels = self._repair_empty(np.argmin(distances, axis=1), distances)
                updated = np.array([X[labels == j].mean(axis=0) for j in range(self.n_clusters)])
                shift = np.linalg.norm(updated - centers)
                unchanged = previous is not None and np.array_equal(labels, previous)
                threshold = self.tol * max(1.0, np.linalg.norm(centers))
                centers = updated
                if unchanged or shift <= threshold:
                    converged = True
                    break
                previous = labels.copy()
            inertia = float(np.sum((X - centers[labels]) ** 2))
            if best is None or inertia < best[0]:
                best = (inertia, centers.copy(), labels.copy(), iteration, converged)
        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_, self.converged_ = best
        return self

    def predict(self, X):
        return np.argmin(self.squared_distances(np.asarray(X), self.cluster_centers_), axis=1)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Verify an actual Power Query export against Python cleaning.')
    parser.add_argument('--verify-powerquery', required=True, metavar='CSV_PATH')
    args = parser.parse_args()
    verify_powerquery_export(args.verify_powerquery)
