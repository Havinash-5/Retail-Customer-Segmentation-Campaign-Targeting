# Retail Customer Segmentation & Campaign Targeting

Team 38 academic project using Python, scikit-learn, Power BI, Power Query, and DAX. The analysis uses retail customer data to investigate a loss-making campaign and evaluate a more selective outreach policy.

## Results

- Cleaned 2,240 source records to 2,236 customer records and built an interactive Power BI report for demographics, spending, campaign response, and data quality.
- Implemented K-means from scratch and selected two segments using silhouette scores and stability across random starts. The implementation matched scikit-learn exactly when both started from the same centers.
- Compared logistic regression with a random forest using nested, grouped cross-validation. The calibrated random forest reached 0.849 ROC-AUC and 0.459 average precision, versus a random average-precision baseline of 0.149.
- At a 27.27% break-even response threshold, the model selected 435 of 2,236 customers and yielded a historical profit projection of 807 monetary units (95% bootstrap interval of 561 to 1,055). Contacting everyone on the same cohort yielded a loss of 3,034 units. The memo proposes a randomized contact/no-contact pilot to measure incremental profit.

## Project files

| File | Purpose |
| --- | --- |
| [Power BI report](power-bi/retail-customer-dashboard.pbix) | Interactive report with synchronized slicers, DAX measures, and the Power Query cleaning pipeline. |
| [Customer segmentation notebook](notebooks/customer-segmentation.ipynb) | Cleaning checks, K-means implementation, cluster validation, and customer personas. |
| [Clustering comparison notebook](notebooks/clustering-methods-comparison.ipynb) | K-means, agglomerative clustering, and DBSCAN on four synthetic datasets. |
| [Clustering report](reports/customer-segmentation-report.pdf) | Detailed clustering results and static previews of all three Power BI pages in the appendix. |
| [Campaign case study notebook](notebooks/campaign-targeting-analysis.ipynb) | Pilot economics, response analysis, leakage checks, model validation, and targeting policies. |
| [CMO memo](reports/campaign-targeting-memo.pdf) | Campaign recommendation and proposed randomized trial. |

The [raw retail data](data/raw/retail-marketing.csv) and [synthetic datasets](data/synthetic) are in `data`. The campaign notebook reads [cleaned customer data](data/processed/customers-cleaned.csv) and [cluster assignments](data/processed/customer-segments.csv). The [Python source](src) is separate from the [Power Query and DAX definitions](power-bi) and the [native export verification record](power-bi/validation/export-checksums.json). The original PDFs may still refer to the coursework filenames.

## Reproduce the analysis

Use Python 3.10.12. From the project root, install the pinned dependencies in the environment used by your notebook kernel.

```bash
python -m pip install -r requirements-python.txt
```

Start the kernel from the project root or the `notebooks` folder. Run the customer segmentation notebook to verify the cleaned export and regenerate cluster assignments. The clustering comparison runs independently, and the campaign case study runs with the supplied cleaned data and cluster assignments.

Open `power-bi/retail-customer-dashboard.pbix` in Power BI Desktop to explore the embedded data. Before refreshing, set its Power Query `SourcePath` parameter to the absolute path of your local `data/raw/retail-marketing.csv` and save the report. The input file is tab-delimited.

## Section 3 evaluation details

The campaign notebook warns if package versions differ from the pinned reference environment. Policy 3 compares the model with the best segment chosen on each outer training fold. That rule selects Cluster 1 and reaches 1,239 customers, with 230 observed responders and a loss of 1,187 monetary units. The leakage diagnostic recomputes the actual Power BI response-rate measure by customer ID and compares the result with the primary predictors.
