# Air Quality Monitoring Station Clustering and PM2.5 Trend Analysis

An analysis of daily PM2.5 measurements from air quality monitoring stations in Bangkok and the surrounding metropolitan region, Thailand, covering **2021-2024**. The project follows the **CRISP-DM** workflow to clean time-series data, group stations with similar pollution patterns, and explore annual, seasonal, and weekday/weekend differences.

## Objectives

- Group monitoring stations with similar PM2.5 patterns.
- Identify station groups with higher pollution levels.
- Examine annual and seasonal changes between 2021 and 2024.
- Compare weekday and weekend PM2.5 levels using a derived traffic index.
- Present station profiles and trends through an interactive dashboard.

## Repository Contents

| File | Description |
| --- | --- |
| [`Group_Assignment2_DataPreparation.ipynb`](Group_Assignment2_DataPreparation.ipynb) | Main notebook: data cleaning, missing-value handling, feature engineering, clustering comparison, and a Gradio dashboard. |
| [`pm25_crisp_dm.py`](pm25_crisp_dm.py) | Separate analysis script with regression models and a four-cluster K-Means configuration. Its workflow differs from the main notebook. |
| [`pm25_crisp_dm_dashboard.png`](pm25_crisp_dm_dashboard.png) | Static dashboard accompanying the separate Python analysis. |

The **main notebook** is the entry point for the data preparation and three-cluster analysis described below.

## Data Source

**Provider:** Pollution Control Department (PCD), Thailand.

**Dataset:** Air quality data from automatic monitoring stations in Bangkok and the metropolitan region, for Buddhist calendar years 2564-2567 (2021-2024).

**Source listed in the project report:** [PCD Government Data Catalog](https://pcd.gdcatalog.go.th/dataset/air-quality-bangkok-metropolitan-region).

The input data consists of daily PM2.5 measurements in micrograms per cubic meter (µg/m³), with a `Date` column and separate columns for monitoring stations. The notebook expects these CSV filenames:

```text
pm2.52021.csv
pm2.52022.csv
pm2.52023.csv
pm2.52024.csv
```

Raw CSV files are **not included** in this repository. Obtain the corresponding annual PM2.5 files from the source and use the filenames above, or update the notebook's file paths.

## Data Preparation

The notebook performs the following steps:

1. Correct a date entry in the 2021 input and reconstruct the full daily calendar for 2023.
2. Parse the different date formats used across years, combine the annual datasets, and sort by date.
3. Consolidate the `72T`, `72T(เก่า)`, and `72T(ใหม่)` station columns into a single `72T` series.
4. Fill missing values according to the length of each internal gap.
5. Convert the data from wide format to long format and remove remaining records without PM2.5 values.
6. Create calendar features and aggregate station-level features for clustering.
7. Standardize the station features with `StandardScaler`.

### Missing-Value Handling

| Gap length | Notebook implementation |
| --- | --- |
| 1-4 days | Forward fill. |
| 5-7 days | Time-based interpolation. |
| 8 days | Interpolate when the surrounding values differ by no more than 20% of their mean; otherwise use day-of-year means. |
| 9-30 days | Fill using day-of-year means. |
| More than 30 days | Leave missing. |

The implementation uses the station-wide mean when a day-of-year mean is unavailable. Leading and trailing missing values generally remain unfilled, with a special case that copies the second day's value into a missing first day when available. Remaining missing measurements are dropped before feature aggregation.

### Clustering Features

- **Monthly profile:** mean PM2.5 for each calendar month.
- **Statistical signature:** mean, standard deviation, maximum, median, and 90th percentile.
- **Traffic index:** mean weekday PM2.5 divided by mean weekend PM2.5.

The traffic index is derived from pollution measurements; it is not a direct measurement of vehicle counts or traffic volume.

## Modeling and Reported Results

The notebook compares **K-Means**, **Agglomerative Clustering**, and **BIRCH** for cluster counts from **2 to 10**, using the silhouette score. The selected configuration is **K-Means with K = 3**, `random_state=42`, and `n_init=10`.

The final report gives the following evaluation results:

| Metric | Reported value |
| --- | --- |
| Silhouette score | 0.331 |
| Calinski-Harabasz index | 47.91 |
| Davies-Bouldin index | 1.039 |

The saved notebook output also records a silhouette score of approximately **0.3311**. The other two metrics above are taken from the report.

The report describes Cluster 1 as having the highest mean PM2.5, followed by Cluster 2 and Cluster 0. It reports higher pollution across groups in 2023 and lower levels in 2024, with a more pronounced weekday/weekend difference in Cluster 2. These are findings from the reported analysis, rather than results independently reproduced for this README. Cluster numbers are model labels, not fixed air-quality categories.

## Run the Main Notebook

The notebook is written for **Google Colab**, using `google.colab.files.upload()` and `/content/` paths.

1. [Open the notebook in Google Colab](https://colab.research.google.com/github/supitcha10/Air-Quality-Monitoring-Station-Clustering-and-PM2.5-Trend-Analysis/blob/main/Group_Assignment2_DataPreparation.ipynb).
2. Upload the four annual CSV files when prompted by the first code cell.
3. Confirm that the uploaded filenames match the paths in the CSV-loading cell.
4. Run the data preparation, feature engineering, and model comparison cells in order.
5. Run **only one** of the two consecutive K-Means fitting and cluster-merge cells. They repeat the same operation; running both can create `cluster_x` and `cluster_y` columns instead of the single `cluster` column required later. Restart the session and repeat the preceding steps if this occurs.
6. Continue through the profile plots, evaluation, Gradio installation, and dashboard cells.

The notebook uses `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `gradio`. If dependencies are missing, install them in a Colab cell:

```python
!pip install pandas numpy matplotlib seaborn scikit-learn gradio
```

The Gradio dashboard includes cluster profiles, PCA-based cluster visualization, station time series and monthly distributions, and a station overview based on the latest available observations. Its launch cell uses `share=True`, which creates a temporary public Gradio link while the session is running.

## Interpretation and Reproducibility Notes

- The report lists only 181 original daily rows for 2023. Reconstructing its calendar does not create observed measurements, so annual comparisons need to account for incomplete coverage and imputation.
- Weekday/weekend differences describe an association. This analysis alone does not establish that traffic caused the observed PM2.5 differences.
- The dashboard uses historical data. Its latest observations refer to the uploaded dataset, rather than a live monitoring feed.
- Air-quality thresholds and risk labels displayed by the existing code are project-defined implementation details; this README does not validate them against current official standards.
- The standalone Python script uses different CSV filenames and hard-coded `/mnt/user-data/` input/output paths. Update those paths before running it separately.
- The raw inputs are unavailable in this repository, so the full pipeline has not been rerun as part of preparing this documentation.

## References

- Pollution Control Department, Thailand. [Air quality data for Bangkok and the metropolitan region](https://pcd.gdcatalog.go.th/dataset/air-quality-bangkok-metropolitan-region), annual datasets for 2021-2024, as cited in the project report.
- Project final report: *การจัดกลุ่มสถานีตรวจวัดและวิเคราะห์แนวโน้มค่าฝุ่น PM2.5* (`FinalReport_กลุ่มม้าลายอ้วน.pdf`), supplied as the documentation reference. The report itself is not included in this repository.
