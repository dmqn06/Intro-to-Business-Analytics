# Module 5B | Customer segmentation and retention recommendations

Merge ml/customer-segmentation into main for Checkpoint 2 before classification.
The independent pipeline uses six numeric behavioral inputs. The notebook
compares six approaches, tests K from 2 to 10 and exports three personas.

## Checks completed
- Ran the segmentation unit tests and the notebook on v1.0-clean.
- Verified 10,000 assignments and all 150 individual lookup predictions.
- Checked the model feature order, sample schema and manifest persona IDs.
- Preserved the original customer CSV and the classification configuration.

## Handoff
Classification should merge main after this PR and populate its metrics,
classifier and reference dataset. MLOps should use the six fields marked
segmentation and map integer predictions to string keys. Refresh all three
artifacts together. The shared manifest version remains 1.0.0 for initial release.
Simulated behavior limits interpretation of observed churn differences.
