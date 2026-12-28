# Avocado ripeness classification

Classifying the ripening stage of Hass avocados from photos with a neural network. Course project in STAN48, Programming for Data Science, at Lund University (2026).

The intended user is a wholesaler who needs only a photo and the number of days in storage.

## Data
[`'Hass' avocado ripening photographic dataset`](https://doi.org/10.17632/3xd9n945v8.1) (Xavier et al., 2024). This project uses front-side photos of avocados stored under ambient conditions: 1,462 images of 143 avocados, labelled with five ripening stages. The data is not included.

## Method
1. Remove the background with `rembg`
2. Keep opaque pixels and draw 650 at random per image
3. Convert to CIELAB and average each channel
4. Split 90/10, grouped by avocado to avoid leakage
5. Standardise the four inputs: L, a, b and day of storage
6. Train an `MLPClassifier`, tuned by grid search with grouped five-fold cross-validation

![Before and after background removal](background_removal.png)

*Original photo (left) and after background removal (right); the checkered area is transparent. Photo from [Xavier et al. (2024)](https://doi.org/10.17632/3xd9n945v8.1), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

The approach is adapted from Nuchtiphong et al. (2026), who predict firmness with regression.

## Results
Accuracy on the held-out set of 137 images: **78%**. The selected model has layers of 100, 50 and 25 neurons, with alpha and learning rate both 0.001. The full write-up is in [`report.pdf`](report.pdf).

| Stage | Precision | Recall |
|---|---|---|
| 1 (unripe) | 0.85 | 0.79 |
| 2 | 0.69 | 0.69 |
| 3 | 0.53 | 0.59 |
| 4 | 0.84 | 0.79 |
| 5 (overripe) | 0.90 | 0.97 |

![Confusion matrix](confusion_matrix.png)

Stage 3 is hardest, probably because it is defined by sparse purple spots that a mean colour does not capture.

## Limitations
The pixel sampling has no fixed random seed, so results and the selected hyperparameters vary somewhat between runs. The figures above are from the run described in the report.

## How to run
Download the data into `data/AvoPics` and `data/Hassdata.xlsx`, then:

```bash
pip install -r requirements.txt
python avocado_ripeness.py
```
