# Mining Seismic Hazard Prediction

Machine learning model for mining safety that predicts hazardous seismic events from sensor readings, so that workers can be warned early. Originally explored for rockfall early warning at an Institute Level Internal Smart India Hackathon, K.L.N. College of Engineering.

## Dataset
Seismic Bumps dataset (UCI Machine Learning Repository): real seismic and seismoacoustic readings from a mine, with 2578 records of which 170 are hazardous events.

Note: this dataset records mining seismic hazards (rockbursts), which is a related but not identical problem to rockfall.

## Approach
- Random Forest classifier
- class_weight="balanced" because hazardous events are rare
- 80/20 stratified train-test split

## Results
- Test accuracy: 91.3%
- Hazardous class: precision 0.21, recall 0.12

Accuracy alone is misleading here, because 93% of the test records are non-hazardous. Recall on the hazardous class is low, so the model needs improvement (for example threshold tuning or resampling) before real use.

## Run
pip install pandas scikit-learn joblib
python rockfall.py
