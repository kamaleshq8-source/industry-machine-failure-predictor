# Industry Machine Failure Predictor

A beginner-friendly Streamlit prototype for the CYBERNOVA team at CMS TechSpark
2026. It demonstrates machine condition monitoring with a Random Forest classifier,
interactive Plotly visualizations, and maintenance guidance.

> **Demonstration only:** Training and dashboard readings are generated synthetic
> data, not real industrial data. No live sensors are connected. Model evaluation
> scores on generated data do not establish real-world performance. Reliable
> operational predictions require representative industrial data, domain review,
> validation, and appropriate safety controls.

## Project structure

```text
machine_failure_predictor/
├── app.py
├── train_model.py
├── prediction.py
├── data_generator.py
├── requirements.txt
├── README.md
└── models/
    └── machine_failure_model.pkl  # created by training; app can create it if missing
```

The dashboard creates `maintenance_reminders.sqlite3` in the project folder
when the dashboard is first opened. Keep this file to retain reminders across
app restarts; it is separate from the machine-learning model.

## Run locally on Windows

1. Open Visual Studio Code, choose **File → Open Folder**, and open the
   `machine_failure_predictor` folder.
2. Install Python 3.12 from the official Python distribution if it is not already
   installed. On a managed computer, use the Python version approved by your
   administrator. Open **Terminal → New Terminal** and create/activate a virtual
   environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation for this terminal, run
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.
3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Train and evaluate the Random Forest model:

   ```powershell
   python train_model.py
   ```

   The command creates `models\machine_failure_model.pkl` and prints accuracy,
   macro precision, macro recall, and a confusion matrix for a held-out synthetic
   test split. These metrics describe only the generated demo data.
5. Start the website:

   ```powershell
   streamlit run app.py
   ```
6. Open the **Local URL** printed in the terminal, usually
   `http://localhost:8501`. Streamlit often opens it automatically.

The app also trains the demonstration model automatically when the saved model
file is missing. Run the explicit training command when you want to inspect the
evaluation output or recreate the model.

## Publish a public website

The recommended free demo host is Streamlit Community Cloud. It needs a public
GitHub repository; this project does not contain any API keys or secrets.

1. Create a public GitHub repository and upload the contents of this folder.
   Do not upload `.venv`, `__pycache__`, or the generated model file.
2. Sign in at <https://share.streamlit.io/> with GitHub and choose **Create app**.
3. Select the repository, branch, and `app.py` as the app entry point.
4. Choose Python 3.12 in the app's advanced settings and deploy.
5. After the build succeeds, Streamlit provides a public `*.streamlit.app` URL.

The cloud app creates its synthetic demonstration model on first start. Public
hosting makes the source code and demo UI accessible to others; do not add private
data, credentials, or confidential project files to the repository.

### If Windows blocks a SciPy file

If training reports that an Application Control policy blocked a SciPy DLL (for
example, `_minpack`), this is a Windows device policy—not a model or Python code
error. Do not disable or work around that policy. Use an administrator-approved
Python installation and ask your administrator to review/allow the SciPy package
for this project. The pinned dependency ranges target Python 3.12 and avoid
unbounded newest releases, but cannot override a device security policy.

## Features

- Fleet overview with normal, warning, and critical machine counts.
- Editable sliders for temperature, vibration, pressure, and runtime.
- Random Forest prediction, estimated failure-risk percentage, class confidence,
  and status-specific maintenance recommendations.
- Temperature, vibration, pressure, fleet-health, and risk-gauge Plotly charts.
- Buttons for generating fresh synthetic sample readings and resetting the demo.
- Dashboard maintenance reminders with persistent SQLite storage, editable service
  dates, and approaching (within 7 days) or overdue notifications.

Status rules and generated labels are for illustrating a machine-learning workflow
only. This prototype must not be used to make real maintenance or safety decisions.
