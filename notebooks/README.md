# Notebook organization

Notebooks are grouped by their primary workflow:

- `data_collection/`: Satellite and ground-observation downloads.
- `data_processing/`: Satellite preprocessing, ground-data compilation, and dataset preparation.
- `visualization/`: Processed satellite-data visualizations and model diagnostics, including champion station-removal sensitivity.
- `modeling/`: LST reconstruction and model diagnostics.

Open the repository root as the VS Code workspace. The workspace notebook setting keeps the repository root as the working directory, which the notebooks use for paths such as `Data/`, `Outputs/`, and `Checkpoints/`.
