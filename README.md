# InvoiceIQ - Invoice Document Classifier 📄

### About the App
InvoiceIQ is a machine learning web app built with Streamlit that automatically classifies invoice documents. 
Upload an invoice PDF and the model predicts the document type/category. 
This helps businesses automate document sorting and data entry.

Note: This is a working prototype.Summarization works well, classification is still being improved.

## Key Features
- **Upload & Predict**: Upload invoice files and get instant classification results
- **ML Powered**: Uses a scikit-learn model trained on invoice data
- **Simple UI**: Clean Streamlit interface, no setup needed for end users
- **Fast**: Real-time predictions once model is loaded

## How the Model Was Trained
1. **Dataset**: Invoice images and data were collected and labeled
2. **Preprocessing**: Text extraction and feature engineering using `Invoice3ML.ipynb`
3. **Training**: `train_model.py` trains a scikit-learn classifier and saves it as `document_model.joblib`
4. **Evaluation**: Model accuracy and metrics were tested in the notebook

If `document_model.joblib` is missing, just run `python train_model.py` to retrain it.

## Tech Stack
- **Frontend**: Streamlit
- **ML/DL**: scikit-learn, joblib, pandas, numpy
- **Language**: Python 3.10+

## How to Run Locally

1. Clone the repo
```bash
git clone https://github.com/Aishani-5/InvApp.streamlit.git
cd InvApp.streamlit
```

2.Install Dependencies
```bash
pip install -r requirements.txt
```

3.Train the model
```bash
python train_model.py
```
4.Run the app
```bash
streamlit run streamlit_app1.py
```
````markdown
##Project Structure
```
InvApp.streamlit/
├── streamlit_app1.py      # Main Streamlit app - UI + Prediction
├── invoice_classifier_fast.pkl # ML Model
├── train_model.py         # Script to train and save the model
├── document_model.joblib  # Trained ML model
├── Invoice3ML.ipynb       # Notebook for data analysis + training
├── requirements.txt       # Python dependencies
└── .gitignore
```
