# Basic ML Models

A very small Python program that trains three machine learning models on the
classic Iris flower dataset and compares how accurate they are.

| Model               | Test accuracy |
| ------------------- | ------------- |
| Random Forest       | 90.0%         |
| Logistic Regression | 96.7%         |
| K-Nearest Neighbors | 100.0%        |

The test set is only 30 flowers, so one wrong answer changes a score by about 3%.

It also saves two heatmaps:

**How the measurements relate to each other**

![Feature correlation heatmap](correlation_heatmap.png)

**Right and wrong answers of the best model**

![Confusion matrix heatmap](confusion_matrix_heatmap.png)

## Run it

```
pip install -r requirements.txt
python models.py
```

The dataset ships with scikit-learn, so nothing needs to be downloaded.
