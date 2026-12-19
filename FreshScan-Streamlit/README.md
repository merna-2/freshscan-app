# FreshScan – one-file Streamlit app

Upload a photo of a fruit or vegetable and get what it is (8 classes) and how fresh it is (Fresh / Semi-Fresh / Rotten).

Files: `streamlit_app.py` (the website), `predictor.py` (TFLite inference, same preprocessing as training), `labels.json`, `model/best_model.tflite`, `samples/` (24 test photos).

## Run locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Deploy (Streamlit Community Cloud)
Put this folder in a public GitHub repo, then on share.streamlit.io choose New app, pick the repo and branch, set Main file path to `streamlit_app.py` (add the folder name in front if it is inside a subfolder), and Deploy. You get a link like `https://<name>.streamlit.app`.

FreshScan is a visual classification prototype, not a food-safety test.
