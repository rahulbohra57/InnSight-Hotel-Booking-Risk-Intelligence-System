# InnSight: predicting hotel booking cancellations

**A model that estimates how likely a booking is to be cancelled, so a hotel can plan for it.**

**[Try the live app](https://hotel-cancellation-case-study.streamlit.app/)**. If it is asleep, click the wake-up button and allow a few minutes.

## The problem

In this case study, a hotel group loses about 33% of its bookings to cancellations, and only about 20% of those rooms are rebooked. The goal is to spot risky bookings early enough to act on them.

## Result

The final model **catches 72% of cancellations, and 77% of the bookings it flags do cancel**. It was trained on 27,093 bookings and tested on 3,583 newer ones, from July 2022 onwards, that it had never seen.

| Model | Accuracy | Cancellations caught (recall) | Flags that were right (precision) | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.80 | 0.59 | 0.75 | 0.66 | 0.84 |
| Random forest | 0.77 | 0.64 | 0.67 | 0.65 | 0.81 |
| Decision tree | 0.82 | 0.76 | 0.72 | 0.74 | 0.87 |
| XGBoost | 0.84 | 0.64 | 0.84 | 0.73 | 0.89 |
| **Decision tree + XGBoost (final)** | **0.83** | **0.72** | **0.77** | **0.74** | **0.89** |

**Why combine two models?** The decision tree catches the most cancellations, but more of its flags are wrong. XGBoost is right most often when it flags a booking, but misses over a third of cancellations. Together they balance the two.

<img src="assets/roc-curve.png" alt="ROC curve for the final model, with an area under the curve of 0.89" width="480">

## What the data shows

Bookings made far in advance are cancelled much more often. Price separates the two groups less clearly.

![Distribution of lead time and room price for cancelled and kept bookings](assets/lead-time-and-price.png)

## Approach

1. Explored the data and ran statistical tests on what relates to cancellation
2. Treated outliers and transformed skewed values
3. Added features such as arrival month, arrival and departure weekday, and total nights
4. Compared four models, using 6-fold cross-validation for tuning, then combined XGBoost with a deeper decision tree
5. Deployed the final model as a Streamlit app

**Built with** Python, pandas, scikit-learn, XGBoost, SciPy and Streamlit. The full analysis is in [the notebook](Hotel%20Cancellation%20Case%20Study%20JUN%2025.ipynb).

## Run it locally

```bash
git clone https://github.com/rahulbohra57/InnSight-Hotel-Booking-Risk-Intelligence-System.git
cd InnSight-Hotel-Booking-Risk-Intelligence-System
pip install -r requirements.txt
streamlit run deployed.py
```
