from flask import Flask, request, render_template, redirect, url_for
import os
from src.logger import logging

app = Flask(__name__)
logging.info("Flask application initialized successfully.")

# Configure upload folder
logging.info("Configuring upload folder for X-ray images.")

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# Ensure upload folder exists
logging.info(f"Checking if upload folder '{UPLOAD_FOLDER}' exists and creating it if necessary.")
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/')
def index():
    logging.info("Rendering index page for file upload.")
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'xray_image' not in request.files:
        return "No file uploaded", 400

    file = request.files['xray_image']
    if file.filename == '':
        return "No file selected", 400

    # Save the uploaded file
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)

    # Placeholder for X-ray analysis logic
    # Here you would integrate your Gemma model or other analysis code
    analysis_result = "Analysis complete. This is a placeholder result. The uploaded image has been saved."

    # For now, return a simple results page
    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Analysis Results</title>
        <link rel="stylesheet" href="{url_for('static', filename='styles.css')}">
    </head>
    <body>
        <header>
            <h1>X-Ray Analysis Results</h1>
        </header>
        <main>
            <section class="results-section">
                <h2>Analysis Result</h2>
                <p>{analysis_result}</p>
                <h3>Uploaded Image</h3>
                <img src="{url_for('static', filename='uploads/' + file.filename)}" alt="Uploaded X-ray" style="max-width: 100%; height: auto;">
                <br><br>
                <a href="{url_for('index')}">Upload Another Image</a>
            </section>
        </main>
        <footer>
            <p>&copy; 2024 X-Ray Diagnostic App</p>
        </footer>
    </body>
    </html>
    """
