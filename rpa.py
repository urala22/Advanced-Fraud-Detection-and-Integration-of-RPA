import streamlit as st
import subprocess

UI_EXEC = r"C:\Users\Srisha Urala\AppData\Local\Programs\UiPath\Studio\UiPath.Studio.exe"
WORKFLOW = r"C:\Users\Srisha Urala\Documents\UiPath\FraudReporting\Main.xaml"

def run_uipath_local():
    # /file runs a specific XAML
    subprocess.Popen([UI_EXEC, "/file", WORKFLOW])

if st.button("Download Fraud Cases"):
    run_uipath_local()
    st.success("FraudReporting robot started locally.")
