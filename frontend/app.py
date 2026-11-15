"""BestFit ML Platform - Streamlit entry point and navigation.

Run from the project root:  streamlit run frontend/app.py
"""
import streamlit as st

PAGES = {
    "Overview": [
        st.Page("home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Data": [
        st.Page("pages/1_Dataset_Manager.py", title="Dataset Manager", icon=":material/upload_file:", url_path="datasets"),
        st.Page("pages/2_Data_Analysis.py", title="Data Analysis", icon=":material/query_stats:", url_path="analysis"),
    ],
    "Modelling": [
        st.Page("pages/3_AutoML_Training.py", title="AutoML Training", icon=":material/model_training:", url_path="training"),
        st.Page("pages/4_Model_Benchmark.py", title="Model Benchmark", icon=":material/leaderboard:", url_path="benchmark"),
        st.Page("pages/5_Model_Explainability.py", title="Model Explainability", icon=":material/psychology:", url_path="explainability"),
    ],
    "Deployment": [
        st.Page("pages/6_Model_Registry.py", title="Model Registry", icon=":material/inventory_2:", url_path="registry"),
        st.Page("pages/7_Prediction_Studio.py", title="Prediction Studio", icon=":material/bolt:", url_path="predict"),
        st.Page("pages/8_API_Documentation.py", title="API Documentation", icon=":material/api:", url_path="api-docs"),
    ],
}

st.navigation(PAGES).run()
