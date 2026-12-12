# Fruit Quality Classification Using Random Forest

## Project overview
This is a beginner-friendly machine-learning demonstration that predicts a fruit quality
category (`Good`, `Average`, or `Poor`) using a Random Forest classifier.

## Important dataset note
`fruit_quality_sample.csv` contains **synthetic example data created for learning**.
It is not collected from real fruit samples. Therefore, this project is a demonstration
of the machine-learning workflow, not a validated real-world fruit quality detector.

## Input features
- `sweetness`: example sweetness score
- `firmness`: example firmness score
- `spots`: example surface-spot score
- `days_after_harvest`: example number of days after harvest

## Requirements
- Python 3
- pandas
- scikit-learn

Install the libraries:
```bash
pip install -r requirements.txt
```

## How to run
Keep `fruit_quality.py` and `fruit_quality_sample.csv` in the same folder, then run:
```bash
python fruit_quality.py
```

## Workflow
1. Read the CSV dataset using pandas.
2. Separate input features and target labels.
3. Split the data into training and testing sets.
4. Train a Random Forest classifier.
5. Evaluate the model.
6. Predict a category for one example fruit.

## Future improvements
- Replace the synthetic sample data with a properly labelled real dataset.
- Collect measurements under consistent conditions.
- Evaluate the model on a larger independent test dataset.
- Add visualizations and a user interface.
