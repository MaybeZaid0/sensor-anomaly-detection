# Unsupervised Early Warning System for Factory Equipment

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)

## Project Overview

This project provides an unsupervised pipeline which monitors real-time telemetry to catch **hidden, sudden anomalies** before they cause catastrophic factory downtime.

Using a dataset of 52 continuous sensor channels from an industrial water pump, this pipeline learns the mathematical baseline of a perfectly healthy machine and triggers automated "Early Warning" flags hours or days before a total system failure (`BROKEN` state).

## Technical Methodology

Industrial sensor data is notoriously noisy and prone to dropping packets. This pipeline addresses real-world factory data challenges:

1. **Data Imputation:** Factory sensors frequently lose power right before a breakdown, recording `NaN` values. I implemented Forward Fill (`ffill`) and Backward Fill (`bfill`) strategies to logically reconstruct missing telemetry without artificially smoothing out the very anomalies we need to detect.
2. **Multivariate Standardization:** Applied `StandardScaler` to bring all 52 sensors (which measure wildly different physical units like pressure, temperature, and vibration) into a unified mathematical space for the AI to analyze.
3. **Isolation Forest Architecture:** Since true hardware failures are extremely rare (severe class imbalance), standard classification fails. I deployed an unsupervised `IsolationForest` to isolate multi-dimensional statistical outliers instead of predicting predefined labels.

## Results & Visualization

<img width="1917" height="937" alt="image" src="https://github.com/user-attachments/assets/50967aec-0b37-49f9-abd8-ff95fd7efca2" />


**Interpreting the Early Warning System:**
* **Blue Line:** The raw telemetry (vibration) of the machine.
* **Red Vertical Lines:** The exact moments of catastrophic hardware failure resulting in zero operational output.
* **Orange Dots (AI Flags):** The Isolation Forest successfully detects multivariate anomalies and triggers warnings **3 to 4 days prior to the actual breakdown**, providing a critical window for maintenance intervention.

## How to Run

1. Clone the repository.
2. Download the "Pump Sensor Data" from Kaggle (author: nphhardy) and place the `sensor.csv` file in the root directory.
3. Install dependencies: `pip install pandas numpy scikit-learn matplotlib`
4. Run the pipeline: `python pump_anomaly_detection.py`
