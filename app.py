from flask import Flask, render_template_string, request, jsonify, send_file
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.units import inch
import io

app = Flask(__name__)

# File paths for model persistence
MODEL_PATH = 'job_role_model.pkl'
VECTORIZER_PATH = 'tfidf_vectorizer.pkl'
ENCODER_PATH = 'label_encoder.pkl'

# Global variables to store the last prediction for report generation
last_prediction = {}

def train_and_save_model():
    """
    Train the machine learning model and save it along with vectorizer and encoder.
    This function is called only if model files don't exist.
    """
    print("\n" + "="*60)
    print("🔄 Training new model...")
    print("="*60)
    
    # Load the dataset
    df = pd.read_csv("job_role_prediction_dataset.csv")
    
    # Initialize label encoder for job roles
    label_encoder = LabelEncoder()
    df['JobRoleEncoded'] = label_encoder.fit_transform(df['JobRole'])
    
    # Combine all skill keywords into a single text feature
    df['keywords'] = df[['Keyword1', 'Keyword2', 'Keyword3', 'Keyword4', 'Keyword5']].agg(' '.join, axis=1)
    
    # Create TF-IDF features from the combined keywords
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['keywords'])
    y = df['JobRoleEncoded']
    
    # Split data for evaluation (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Random Forest Classifier
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train, y_train)
    
    # Model Evaluation
    y_pred = rf_classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    print("\n🔢 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save model, vectorizer, and encoder using joblib
    joblib.dump(rf_classifier, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    
    print(f"\n💾 Model saved to {MODEL_PATH}")
    print(f"💾 Vectorizer saved to {VECTORIZER_PATH}")
    print(f"💾 Encoder saved to {ENCODER_PATH}")
    print("="*60 + "\n")
    
    return rf_classifier, vectorizer, label_encoder

def load_model():
    """
    Load the pre-trained model, vectorizer, and encoder from disk.
    If they don't exist, train a new model.
    """
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH) and os.path.exists(ENCODER_PATH):
        print("\n" + "="*60)
        print("📂 Loading existing model...")
        print("="*60)
        
        rf_classifier = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        label_encoder = joblib.load(ENCODER_PATH)
        
        print(f"✅ Model loaded from {MODEL_PATH}")
        print(f"✅ Vectorizer loaded from {VECTORIZER_PATH}")
        print(f"✅ Encoder loaded from {ENCODER_PATH}")
        print("="*60 + "\n")
        
        return rf_classifier, vectorizer, label_encoder
    else:
        # Train and save if model doesn't exist
        return train_and_save_model()

# Load or train the model at startup
rf_classifier, vectorizer, label_encoder = load_model()

def generate_pdf_report(prediction_data):
    """
    Generate a PDF report with prediction results, alternative roles, and roadmap.
    Uses ReportLab to create a professional-looking document.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    elements = []
    styles = getSampleStyleSheet()
    
    # Custom title style
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=20,
        alignment=1  # Center alignment
    )
    
    # Add title
    title = Paragraph("Career Prediction Report", title_style)
    elements.append(title)
    elements.append(Spacer(1, 0.2*inch))
    
    # Add generation date
    date_text = Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", styles['Normal'])
    elements.append(date_text)
    elements.append(Spacer(1, 0.3*inch))
    
    # Main Prediction Section
    section_title = Paragraph("<b>Primary Prediction</b>", styles['Heading2'])
    elements.append(section_title)
    elements.append(Spacer(1, 0.1*inch))
    
    # Prediction results table
    data = [
        ['Predicted Job Role', prediction_data['role']],
        ['Confidence Score', f"{prediction_data['confidence']}%"],
        ['Skills Entered', ', '.join(prediction_data['skills'])]
    ]
    
    table = Table(data, colWidths=[2*inch, 4.5*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#667eea')),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('TOPPADDING', (0, 0), (-1, -1), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BACKGROUND', (1, 0), (1, -1), colors.beige),
    ]))
    
    elements.append(table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Alternative Roles Section
    if prediction_data.get('alternative_roles'):
        alt_title = Paragraph("<b>Alternative Career Paths</b>", styles['Heading2'])
        elements.append(alt_title)
        elements.append(Spacer(1, 0.1*inch))
        
        alt_data = [['Role', 'Match Probability']]
        for alt_role in prediction_data['alternative_roles']:
            alt_data.append([alt_role['role'], f"{alt_role['confidence']}%"])
        
        alt_table = Table(alt_data, colWidths=[4*inch, 2.5*inch])
        alt_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#764ba2')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
        ]))
        
        elements.append(alt_table)
        elements.append(Spacer(1, 0.3*inch))
    
    # Career Roadmap Section
    if prediction_data.get('roadmap'):
        roadmap_title = Paragraph("<b>Career Development Roadmap</b>", styles['Heading2'])
        elements.append(roadmap_title)
        elements.append(Spacer(1, 0.1*inch))
        
        roadmap = prediction_data['roadmap']
        
        # Add roadmap steps
        for i, step in enumerate(roadmap['steps'], 1):
            step_text = f"<b>Step {i}: {step['title']}</b> ({step['duration']})<br/>{step['description']}"
            step_para = Paragraph(step_text, styles['Normal'])
            elements.append(step_para)
            elements.append(Spacer(1, 0.15*inch))
        
        # Add resources
        elements.append(Spacer(1, 0.2*inch))
        resources_title = Paragraph("<b>Recommended Learning Resources</b>", styles['Heading3'])
        elements.append(resources_title)
        elements.append(Spacer(1, 0.1*inch))
        
        for resource in roadmap['resources']:
            resource_text = f"• <b>{resource['name']}:</b> <link href='{resource['url']}'>{resource['url']}</link>"
            resource_para = Paragraph(resource_text, styles['Normal'])
            elements.append(resource_para)
            elements.append(Spacer(1, 0.05*inch))
        
        # Add companies section
        if roadmap.get('companies'):
            elements.append(Spacer(1, 0.3*inch))
            companies_title = Paragraph("<b>Top Companies Hiring for This Role</b>", styles['Heading3'])
            elements.append(companies_title)
            elements.append(Spacer(1, 0.1*inch))
            
            # Create companies table
            company_data = [['Company Name', 'Industry/Type', 'Careers Page']]
            for company in roadmap['companies'][:8]:  # Limit to 8 companies in PDF
                company_data.append([
                    company['name'],
                    company['type'],
                    Paragraph(f"<link href='{company['url']}'>Apply Here</link>", styles['Normal'])
                ])
            
            company_table = Table(company_data, colWidths=[2*inch, 2*inch, 2.5*inch])
            company_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
                ('TOPPADDING', (0, 0), (-1, -1), 10),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
            ]))
            
            elements.append(company_table)
    
    elements.append(Spacer(1, 0.3*inch))
    
    # Footer
    footer = Paragraph(
        "<i>This report was generated by the AI-Powered Job Role Prediction System. "
        "Visit the resources above to start your learning journey!</i>",
        styles['Italic']
    )
    elements.append(footer)
    
    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Job Role Predictor - AI Career Guidance</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            overflow-x: hidden;
        }

        /* Animated background particles */
        .particle {
            position: fixed;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 50%;
            pointer-events: none;
            animation: float 15s infinite;
        }

        @keyframes float {
            0%, 100% { transform: translateY(0) translateX(0); }
            25% { transform: translateY(-100px) translateX(50px); }
            50% { transform: translateY(-50px) translateX(-50px); }
            75% { transform: translateY(-150px) translateX(100px); }
        }

        .container {
            max-width: 900px;
            width: 100%;
            background: rgba(255, 255, 255, 0.98);
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            overflow: hidden;
            animation: slideUp 0.6s ease;
            position: relative;
            z-index: 10;
        }

        @keyframes slideUp {
            from {
                opacity: 0;
                transform: translateY(40px) scale(0.95);
            }
            to {
                opacity: 1;
                transform: translateY(0) scale(1);
            }
        }

        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 50px 30px;
            text-align: center;
            position: relative;
            overflow: hidden;
        }

        .header::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
            animation: pulse 4s ease-in-out infinite;
        }

        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.1); }
        }

        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            font-weight: 700;
            position: relative;
            z-index: 1;
        }

        .header p {
            font-size: 1.1em;
            opacity: 0.95;
            position: relative;
            z-index: 1;
        }

        .content {
            padding: 40px 30px;
        }

        /* About Section */
        .about-section {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 25px;
            border-radius: 15px;
            margin-bottom: 30px;
            animation: slideInLeft 0.5s ease forwards;
            opacity: 0;
            animation-delay: 0.1s;
        }

        @keyframes slideInLeft {
            from {
                opacity: 0;
                transform: translateX(-30px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }

        .about-section h2 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.5em;
        }

        .about-section p {
            color: #555;
            line-height: 1.6;
            margin-bottom: 10px;
        }

        .input-group {
            margin-bottom: 25px;
            animation: slideInLeft 0.5s ease forwards;
            opacity: 0;
        }

        .input-group:nth-child(2) { animation-delay: 0.2s; }
        .input-group:nth-child(3) { animation-delay: 0.3s; }
        .input-group:nth-child(4) { animation-delay: 0.4s; }
        .input-group:nth-child(5) { animation-delay: 0.5s; }
        .input-group:nth-child(6) { animation-delay: 0.6s; }

        .input-group label {
            display: block;
            margin-bottom: 8px;
            color: #333;
            font-weight: 600;
            font-size: 0.95em;
        }

        .skill-input {
            width: 100%;
            padding: 14px 18px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 1em;
            transition: all 0.3s ease;
            background: white;
        }

        .skill-input:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
            transform: translateY(-2px);
        }

        .predict-btn {
            width: 100%;
            padding: 16px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            margin-top: 10px;
            position: relative;
            overflow: hidden;
        }

        .predict-btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.5);
        }

        .result-container {
            margin-top: 30px;
            padding: 35px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 15px;
            display: none;
            animation: resultSlideIn 0.6s ease;
        }

        .result-container.show {
            display: block;
        }

        .result-role {
            font-size: 2.5em;
            color: #667eea;
            font-weight: 700;
            margin-bottom: 10px;
        }

        .download-btn {
            display: inline-block;
            margin-top: 20px;
            padding: 12px 30px;
            background: #667eea;
            color: white;
            border-radius: 8px;
            text-decoration: none;
            font-weight: 600;
            transition: all 0.3s ease;
        }

        .download-btn:hover {
            background: #5568d3;
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
        }

        /* Alternative Roles Styling */
        .alt-role-card {
            padding: 15px;
            margin: 10px 0;
            background: white;
            border-left: 4px solid #764ba2;
            border-radius: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: all 0.3s ease;
        }

        .alt-role-card:hover {
            transform: translateX(5px);
            box-shadow: 0 3px 10px rgba(118, 75, 162, 0.2);
        }

        .alt-role-name {
            font-weight: 600;
            color: #333;
        }

        .alt-role-confidence {
            color: #764ba2;
            font-weight: 700;
        }

        /* Roadmap Styling */
        .roadmap-step {
            padding: 20px;
            margin: 15px 0;
            background: white;
            border-radius: 10px;
            border-left: 5px solid #667eea;
            transition: all 0.3s ease;
        }

        .roadmap-step:hover {
            transform: translateX(5px);
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.2);
        }

        .roadmap-step-title {
            color: #667eea;
            font-size: 1.1em;
            font-weight: 600;
            margin-bottom: 8px;
        }

        .roadmap-step-duration {
            display: inline-block;
            background: #667eea;
            color: white;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 0.85em;
            margin-left: 10px;
        }

        .roadmap-step-description {
            color: #555;
            line-height: 1.6;
            margin-top: 10px;
        }

        .resource-link {
            display: block;
            padding: 10px 15px;
            margin: 8px 0;
            background: white;
            color: #667eea;
            text-decoration: none;
            border-radius: 8px;
            border: 2px solid #667eea;
            transition: all 0.3s ease;
        }

        .resource-link:hover {
            background: #667eea;
            color: white;
            transform: translateX(5px);
        }

        /* Company Card Styling */
        .company-card {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 15px 20px;
            margin: 10px 0;
            background: white;
            border-radius: 10px;
            border-left: 4px solid #667eea;
            transition: all 0.3s ease;
            text-decoration: none;
            color: inherit;
        }

        .company-card:hover {
            transform: translateX(5px);
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        }

        .company-info {
            flex: 1;
        }

        .company-name {
            font-size: 1.1em;
            font-weight: 600;
            color: #333;
            margin-bottom: 5px;
        }

        .company-type {
            font-size: 0.9em;
            color: #667eea;
            font-weight: 500;
        }

        .company-apply-btn {
            padding: 8px 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 6px;
            font-weight: 600;
            transition: all 0.3s ease;
        }

        .company-card:hover .company-apply-btn {
            transform: scale(1.05);
        }

        /* Team Footer */
        .team-footer {
            background: #2d3748;
            color: white;
            padding: 30px;
            text-align: center;
        }

        .team-footer h3 {
            margin-bottom: 15px;
            color: #667eea;
        }

        .team-footer p {
            margin: 5px 0;
            opacity: 0.9;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }

        .loading.show {
            display: block;
        }

        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <!-- Background particles -->
    <div class="particle" style="width: 60px; height: 60px; top: 10%; left: 10%;"></div>
    <div class="particle" style="width: 40px; height: 40px; top: 80%; left: 80%; animation-delay: 2s;"></div>
    <div class="particle" style="width: 80px; height: 80px; top: 50%; left: 5%; animation-delay: 4s;"></div>
    <div class="particle" style="width: 50px; height: 50px; top: 20%; right: 10%; animation-delay: 1s;"></div>

    <div class="container">
        <div class="header">
            <h1>🎯 AI Job Role Predictor</h1>
            <p>Discover your ideal career path with machine learning</p>
        </div>
        
        <div class="content">
            <!-- About Section -->
            <div class="about-section">
                <h2>📖 About This Project</h2>
                <p><strong>Objective:</strong> This system uses Machine Learning (TF-IDF + Random Forest) to predict suitable job roles based on your technical skills.</p>
                <p><strong>Technology Stack:</strong> Flask (Backend), Scikit-learn (ML), ReportLab (PDF Generation), Joblib (Model Persistence)</p>
                <p><strong>Dataset:</strong> Trained on {{num_samples}} professional skill-role mappings across {{num_roles}} different tech career paths.</p>
            </div>

            <form id="predictionForm">
                <div class="input-group">
                    <label for="skill1">Primary Skill *</label>
                    <input type="text" id="skill1" name="skill1" class="skill-input" placeholder="e.g., Python" required>
                </div>
                
                <div class="input-group">
                    <label for="skill2">Skill 2</label>
                    <input type="text" id="skill2" name="skill2" class="skill-input" placeholder="e.g., Machine Learning">
                </div>
                
                <div class="input-group">
                    <label for="skill3">Skill 3</label>
                    <input type="text" id="skill3" name="skill3" class="skill-input" placeholder="e.g., SQL">
                </div>
                
                <div class="input-group">
                    <label for="skill4">Skill 4</label>
                    <input type="text" id="skill4" name="skill4" class="skill-input" placeholder="e.g., Data Analysis">
                </div>
                
                <div class="input-group">
                    <label for="skill5">Skill 5</label>
                    <input type="text" id="skill5" name="skill5" class="skill-input" placeholder="e.g., Statistics">
                </div>
                
                <button type="submit" class="predict-btn">🚀 Predict My Job Role</button>
            </form>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p style="margin-top: 10px; color: #667eea;">Analyzing your skills...</p>
            </div>
            
            <div class="result-container" id="resultContainer">
                <div style="font-size: 1.2em; color: #333; margin-bottom: 10px;">🎉 Your Predicted Role:</div>
                <div class="result-role" id="predictedRole"></div>
                <div style="font-size: 1.1em; color: #555; margin-bottom: 20px;">
                    Confidence: <strong id="confidence"></strong>
                </div>
                <div style="margin-top: 15px;">
                    <strong>Your Skills:</strong> <span id="skillsList"></span>
                </div>
                
                <!-- Alternative Roles Section -->
                <div id="alternativeRolesSection" style="margin-top: 30px; display: none;">
                    <h3 style="color: #667eea; margin-bottom: 15px;">🔄 Alternative Career Paths</h3>
                    <div id="alternativeRolesList"></div>
                </div>
                
                <!-- Career Roadmap Section -->
                <div id="roadmapSection" style="margin-top: 30px;">
                    <h3 style="color: #667eea; margin-bottom: 15px;">🗺️ Your Career Development Roadmap</h3>
                    <div id="roadmapSteps"></div>
                    
                    <div style="margin-top: 25px; padding: 20px; background: rgba(255,255,255,0.7); border-radius: 10px;">
                        <h4 style="color: #764ba2; margin-bottom: 10px;">📚 Recommended Learning Resources</h4>
                        <div id="resourcesList"></div>
                    </div>
                </div>
                
                <!-- Companies Section -->
                <div id="companiesSection" style="margin-top: 30px;">
                    <h3 style="color: #667eea; margin-bottom: 15px;">🏢 Top Companies Hiring for This Role</h3>
                    <p style="color: #555; margin-bottom: 15px;">Here are some leading companies where you can apply:</p>
                    <div id="companiesList"></div>
                </div>
                
                <a href="/download_report" class="download-btn" id="downloadBtn">📥 Download Complete PDF Report</a>
            </div>
        </div>

        <!-- Team Footer -->
        <div class="team-footer">
            <h3>👥 Project Team</h3>
            <p><strong>Final Year Engineering Project</strong></p>
            <p>Developed by: [Your Name] | [Team Member 2] | [Team Member 3]</p>
            <p>Guide: [Professor Name]</p>
            <p>Department of Computer Engineering | [Year]</p>
        </div>
    </div>

    <script>
        // Handle form submission
        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            // Collect form data
            const formData = new FormData(e.target);
            const skills = {};
            for (let [key, value] of formData.entries()) {
                skills[key] = value;
            }
            
            // Show loading state
            document.getElementById('loading').classList.add('show');
            document.getElementById('resultContainer').classList.remove('show');
            
            try {
                // Send prediction request to backend
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(skills)
                });
                
                const data = await response.json();
                
                // Hide loading
                document.getElementById('loading').classList.remove('show');
                
                // Display main prediction
                document.getElementById('predictedRole').textContent = data.role;
                document.getElementById('confidence').textContent = data.confidence + '%';
                document.getElementById('skillsList').textContent = data.skills.join(', ');
                
                // Display alternative roles if available
                if (data.alternative_roles && data.alternative_roles.length > 0) {
                    const altSection = document.getElementById('alternativeRolesSection');
                    const altList = document.getElementById('alternativeRolesList');
                    altList.innerHTML = '';
                    
                    data.alternative_roles.forEach(alt => {
                        const altCard = document.createElement('div');
                        altCard.className = 'alt-role-card';
                        altCard.innerHTML = `
                            <span class="alt-role-name">${alt.role}</span>
                            <span class="alt-role-confidence">${alt.confidence}% match</span>
                        `;
                        altList.appendChild(altCard);
                    });
                    
                    altSection.style.display = 'block';
                } else {
                    document.getElementById('alternativeRolesSection').style.display = 'none';
                }
                
                // Display career roadmap
                if (data.roadmap && data.roadmap.steps) {
                    const roadmapSteps = document.getElementById('roadmapSteps');
                    roadmapSteps.innerHTML = '';
                    
                    data.roadmap.steps.forEach((step, index) => {
                        const stepDiv = document.createElement('div');
                        stepDiv.className = 'roadmap-step';
                        stepDiv.innerHTML = `
                            <div class="roadmap-step-title">
                                ${index + 1}. ${step.title}
                                <span class="roadmap-step-duration">${step.duration}</span>
                            </div>
                            <div class="roadmap-step-description">${step.description}</div>
                        `;
                        roadmapSteps.appendChild(stepDiv);
                    });
                    
                    // Display learning resources
                    const resourcesList = document.getElementById('resourcesList');
                    resourcesList.innerHTML = '';
                    
                    data.roadmap.resources.forEach(resource => {
                        const resourceLink = document.createElement('a');
                        resourceLink.className = 'resource-link';
                        resourceLink.href = resource.url;
                        resourceLink.target = '_blank';
                        resourceLink.textContent = `🔗 ${resource.name}`;
                        resourcesList.appendChild(resourceLink);
                    });
                    
                    // Display hiring companies
                    if (data.roadmap.companies) {
                        const companiesList = document.getElementById('companiesList');
                        companiesList.innerHTML = '';
                        
                        data.roadmap.companies.forEach(company => {
                            const companyCard = document.createElement('a');
                            companyCard.className = 'company-card';
                            companyCard.href = company.url;
                            companyCard.target = '_blank';
                            companyCard.innerHTML = `
                                <div class="company-info">
                                    <div class="company-name">${company.name}</div>
                                    <div class="company-type">${company.type}</div>
                                </div>
                                <div class="company-apply-btn">View Careers →</div>
                            `;
                            companiesList.appendChild(companyCard);
                        });
                    }
                }
                
                document.getElementById('resultContainer').classList.add('show');
                
                // Smooth scroll to results
                setTimeout(() => {
                    document.getElementById('resultContainer').scrollIntoView({ 
                        behavior: 'smooth', 
                        block: 'nearest' 
                    });
                }, 100);
                
            } catch (error) {
                document.getElementById('loading').classList.remove('show');
                alert('Error predicting job role. Please try again.');
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Main page route - displays the prediction form"""
    # Load dataset info for the about section
    df = pd.read_csv("job_role_prediction_dataset.csv")
    num_samples = len(df)
    num_roles = len(df['JobRole'].unique())
    
    return render_template_string(HTML_TEMPLATE, num_samples=num_samples, num_roles=num_roles)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint - receives skills and returns predicted job role.
    Uses the pre-trained model loaded at startup.
    Also returns alternative roles and career roadmap.
    """
    data = request.json
    
    # Collect and clean skills from the request
    skills = []
    for i in range(1, 6):
        skill = data.get(f'skill{i}', '').strip()
        if skill:
            skills.append(skill)
    
    # Pad with empty strings if less than 5 skills provided
    while len(skills) < 5:
        skills.append('')
    
    # Create input string for TF-IDF transformation
    input_keywords = ' '.join(skills)
    
    # Transform input using the loaded vectorizer
    X_input = vectorizer.transform([input_keywords])
    
    # Make prediction using the loaded model
    prediction = rf_classifier.predict(X_input)[0]
    probabilities = rf_classifier.predict_proba(X_input)[0]
    
    # Decode the predicted job role
    predicted_role = label_encoder.inverse_transform([prediction])[0]
    confidence = round(max(probabilities) * 100, 2)
    
    # Get top 3 alternative roles with their probabilities
    top_indices = probabilities.argsort()[-3:][::-1]  # Top 3 indices
    alternative_roles = []
    for idx in top_indices[1:]:  # Skip the first one (main prediction)
        role_name = label_encoder.inverse_transform([idx])[0]
        role_confidence = round(probabilities[idx] * 100, 2)
        if role_confidence > 5:  # Only show if confidence > 5%
            alternative_roles.append({
                'role': role_name,
                'confidence': role_confidence
            })
    
    # Get roadmap for the predicted role
    roadmap = get_career_roadmap(predicted_role)
    
    # Store prediction data for PDF generation
    global last_prediction
    last_prediction = {
        'role': predicted_role,
        'confidence': confidence,
        'skills': [s for s in skills if s],
        'alternative_roles': alternative_roles,
        'roadmap': roadmap
    }
    
    return jsonify({
        'role': predicted_role,
        'confidence': confidence,
        'skills': [s for s in skills if s],
        'alternative_roles': alternative_roles,
        'roadmap': roadmap
    })

def get_career_roadmap(role):
    """
    Returns a structured career roadmap with learning paths and resources
    for the predicted job role.
    """
    roadmaps = {
        'Data Scientist': {
            'steps': [
                {
                    'title': 'Master Python & R Programming',
                    'description': 'Learn Python libraries like NumPy, Pandas, and R for statistical analysis. Build strong programming fundamentals.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Statistics & Mathematics',
                    'description': 'Study probability, hypothesis testing, linear algebra, and calculus. These are essential for understanding ML algorithms.',
                    'duration': '3-4 months'
                },
                {
                    'title': 'Machine Learning & Deep Learning',
                    'description': 'Learn supervised/unsupervised learning, neural networks, and deep learning frameworks like TensorFlow and PyTorch.',
                    'duration': '4-6 months'
                },
                {
                    'title': 'Data Visualization & Communication',
                    'description': 'Master tools like Matplotlib, Seaborn, Tableau, and Power BI to communicate insights effectively.',
                    'duration': '1-2 months'
                },
                {
                    'title': 'Build Projects & Portfolio',
                    'description': 'Create end-to-end ML projects, participate in Kaggle competitions, and showcase your work on GitHub.',
                    'duration': 'Ongoing'
                }
            ],
            'resources': [
                {'name': 'Coursera Machine Learning', 'url': 'https://www.coursera.org/specializations/machine-learning-introduction'},
                {'name': 'Kaggle Learn', 'url': 'https://www.kaggle.com/learn'},
                {'name': 'Fast.ai', 'url': 'https://www.fast.ai/'},
                {'name': 'DeepLearning.AI', 'url': 'https://www.deeplearning.ai/'},
                {'name': 'DataCamp', 'url': 'https://www.datacamp.com/'}
            ],
            'companies': [
                {'name': 'Google', 'type': 'Tech Giant', 'url': 'https://careers.google.com/'},
                {'name': 'Microsoft', 'type': 'Tech Giant', 'url': 'https://careers.microsoft.com/'},
                {'name': 'Amazon (AWS)', 'type': 'Cloud/E-commerce', 'url': 'https://www.amazon.jobs/'},
                {'name': 'Meta (Facebook)', 'type': 'Social Media', 'url': 'https://www.metacareers.com/'},
                {'name': 'Netflix', 'type': 'Streaming/Entertainment', 'url': 'https://jobs.netflix.com/'},
                {'name': 'IBM', 'type': 'Enterprise Tech', 'url': 'https://www.ibm.com/careers'},
                {'name': 'Accenture', 'type': 'Consulting', 'url': 'https://www.accenture.com/careers'},
                {'name': 'Deloitte', 'type': 'Consulting', 'url': 'https://www2.deloitte.com/careers'},
                {'name': 'McKinsey & Company', 'type': 'Consulting', 'url': 'https://www.mckinsey.com/careers'},
                {'name': 'Flipkart', 'type': 'Indian E-commerce', 'url': 'https://www.flipkartcareers.com/'},
                {'name': 'Swiggy', 'type': 'Indian Food-tech', 'url': 'https://careers.swiggy.com/'},
                {'name': 'Ola', 'type': 'Indian Mobility', 'url': 'https://www.olacabs.com/careers'}
            ]
        },
        'DevOps Engineer': {
            'steps': [
                {
                    'title': 'Linux & Shell Scripting',
                    'description': 'Master Linux commands, bash scripting, and system administration. Understand file systems and permissions.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Version Control & Git',
                    'description': 'Learn Git workflows, branching strategies, and collaboration practices. Master GitHub/GitLab.',
                    'duration': '1-2 months'
                },
                {
                    'title': 'CI/CD & Automation',
                    'description': 'Implement continuous integration and deployment using Jenkins, GitLab CI, or GitHub Actions.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Containers & Orchestration',
                    'description': 'Master Docker containerization and Kubernetes for container orchestration at scale.',
                    'duration': '3-4 months'
                },
                {
                    'title': 'Cloud Platforms & Infrastructure',
                    'description': 'Learn AWS/Azure/GCP, Infrastructure as Code (Terraform), and monitoring tools like Prometheus.',
                    'duration': '4-5 months'
                }
            ],
            'resources': [
                {'name': 'Docker Documentation', 'url': 'https://docs.docker.com/'},
                {'name': 'Kubernetes.io', 'url': 'https://kubernetes.io/docs/tutorials/'},
                {'name': 'AWS Training', 'url': 'https://aws.amazon.com/training/'},
                {'name': 'Linux Academy', 'url': 'https://learn.acloud.guru/'},
                {'name': 'DevOps Roadmap', 'url': 'https://roadmap.sh/devops'}
            ],
            'companies': [
                {'name': 'Amazon Web Services', 'type': 'Cloud Provider', 'url': 'https://www.amazon.jobs/'},
                {'name': 'Microsoft Azure', 'type': 'Cloud Provider', 'url': 'https://careers.microsoft.com/'},
                {'name': 'Google Cloud', 'type': 'Cloud Provider', 'url': 'https://careers.google.com/'},
                {'name': 'Red Hat', 'type': 'Enterprise Linux', 'url': 'https://www.redhat.com/en/jobs'},
                {'name': 'HashiCorp', 'type': 'Infrastructure Software', 'url': 'https://www.hashicorp.com/careers'},
                {'name': 'Docker Inc.', 'type': 'Container Platform', 'url': 'https://www.docker.com/careers/'},
                {'name': 'GitLab', 'type': 'DevOps Platform', 'url': 'https://about.gitlab.com/jobs/'},
                {'name': 'Atlassian', 'type': 'Software/DevOps Tools', 'url': 'https://www.atlassian.com/company/careers'},
                {'name': 'Netflix', 'type': 'Streaming', 'url': 'https://jobs.netflix.com/'},
                {'name': 'Uber', 'type': 'Mobility', 'url': 'https://www.uber.com/careers/'},
                {'name': 'Razorpay', 'type': 'Indian Fintech', 'url': 'https://razorpay.com/jobs/'},
                {'name': 'Zerodha', 'type': 'Indian Fintech', 'url': 'https://zerodha.tech/careers/'}
            ]
        },
        'Project Manager': {
            'steps': [
                {
                    'title': 'Project Management Fundamentals',
                    'description': 'Learn project lifecycle, scope management, and stakeholder communication. Study PMBOK guide fundamentals.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Agile & Scrum Methodologies',
                    'description': 'Master Agile methodologies, Scrum framework, sprint planning, and daily standups. Get Scrum Master certified.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Project Management Tools',
                    'description': 'Learn project management tools like Jira, Trello, Asana, and Microsoft Project for efficient planning.',
                    'duration': '1-2 months'
                },
                {
                    'title': 'Leadership & Communication',
                    'description': 'Develop soft skills, conflict resolution, team motivation, and effective presentation techniques.',
                    'duration': 'Ongoing'
                },
                {
                    'title': 'Risk & Quality Management',
                    'description': 'Learn risk assessment, mitigation strategies, quality assurance, and project documentation.',
                    'duration': '2-3 months'
                }
            ],
            'resources': [
                {'name': 'PMI Certification', 'url': 'https://www.pmi.org/certifications'},
                {'name': 'Scrum.org', 'url': 'https://www.scrum.org/'},
                {'name': 'Coursera PM', 'url': 'https://www.coursera.org/google-certificates/project-management-certificate'},
                {'name': 'Udemy Agile', 'url': 'https://www.udemy.com/topic/agile/'},
                {'name': 'LinkedIn Learning', 'url': 'https://www.linkedin.com/learning/topics/project-management'}
            ],
            'companies': [
                {'name': 'Accenture', 'type': 'Consulting', 'url': 'https://www.accenture.com/careers'},
                {'name': 'Deloitte', 'type': 'Consulting', 'url': 'https://www2.deloitte.com/careers'},
                {'name': 'PwC', 'type': 'Consulting', 'url': 'https://www.pwc.com/careers'},
                {'name': 'EY', 'type': 'Consulting', 'url': 'https://www.ey.com/careers'},
                {'name': 'KPMG', 'type': 'Consulting', 'url': 'https://home.kpmg/careers'},
                {'name': 'McKinsey & Company', 'type': 'Management Consulting', 'url': 'https://www.mckinsey.com/careers'},
                {'name': 'BCG', 'type': 'Management Consulting', 'url': 'https://careers.bcg.com/'},
                {'name': 'Bain & Company', 'type': 'Management Consulting', 'url': 'https://www.bain.com/careers/'},
                {'name': 'IBM', 'type': 'Tech Consulting', 'url': 'https://www.ibm.com/careers'},
                {'name': 'Infosys', 'type': 'Indian IT Services', 'url': 'https://www.infosys.com/careers/'},
                {'name': 'TCS', 'type': 'Indian IT Services', 'url': 'https://www.tcs.com/careers'},
                {'name': 'Wipro', 'type': 'Indian IT Services', 'url': 'https://careers.wipro.com/'}
            ]
        },
        'Software Engineer': {
            'steps': [
                {
                    'title': 'Programming Fundamentals',
                    'description': 'Master at least one language (Java, C++, Python). Learn data structures and algorithms thoroughly.',
                    'duration': '3-4 months'
                },
                {
                    'title': 'System Design & Architecture',
                    'description': 'Study scalable architecture, design patterns, microservices, and distributed systems concepts.',
                    'duration': '3-4 months'
                },
                {
                    'title': 'Database & APIs',
                    'description': 'Learn SQL and NoSQL databases, RESTful API design, and GraphQL. Understand ACID properties.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Testing & Best Practices',
                    'description': 'Master unit testing, TDD, code reviews, and clean code principles. Learn debugging techniques.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Build & Deploy Projects',
                    'description': 'Create full-stack applications, contribute to open source, and prepare for coding interviews.',
                    'duration': 'Ongoing'
                }
            ],
            'resources': [
                {'name': 'LeetCode', 'url': 'https://leetcode.com/'},
                {'name': 'GeeksforGeeks', 'url': 'https://www.geeksforgeeks.org/'},
                {'name': 'System Design Primer', 'url': 'https://github.com/donnemartin/system-design-primer'},
                {'name': 'freeCodeCamp', 'url': 'https://www.freecodecamp.org/'},
                {'name': 'Codecademy', 'url': 'https://www.codecademy.com/'}
            ],
            'companies': [
                {'name': 'Google', 'type': 'Tech Giant', 'url': 'https://careers.google.com/'},
                {'name': 'Microsoft', 'type': 'Tech Giant', 'url': 'https://careers.microsoft.com/'},
                {'name': 'Amazon', 'type': 'E-commerce/Cloud', 'url': 'https://www.amazon.jobs/'},
                {'name': 'Apple', 'type': 'Consumer Electronics', 'url': 'https://www.apple.com/careers/'},
                {'name': 'Meta (Facebook)', 'type': 'Social Media', 'url': 'https://www.metacareers.com/'},
                {'name': 'Netflix', 'type': 'Streaming', 'url': 'https://jobs.netflix.com/'},
                {'name': 'Spotify', 'type': 'Music Streaming', 'url': 'https://www.lifeatspotify.com/'},
                {'name': 'Adobe', 'type': 'Creative Software', 'url': 'https://www.adobe.com/careers.html'},
                {'name': 'Salesforce', 'type': 'CRM/Cloud', 'url': 'https://www.salesforce.com/company/careers/'},
                {'name': 'Infosys', 'type': 'Indian IT Services', 'url': 'https://www.infosys.com/careers/'},
                {'name': 'Zoho', 'type': 'Indian SaaS', 'url': 'https://www.zoho.com/careers/'},
                {'name': 'Freshworks', 'type': 'Indian SaaS', 'url': 'https://www.freshworks.com/company/careers/'}
            ]
        },
        'Web Developer': {
            'steps': [
                {
                    'title': 'HTML, CSS & JavaScript',
                    'description': 'Master HTML5 semantics, CSS3 styling, Flexbox, Grid, and vanilla JavaScript fundamentals.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Frontend Frameworks',
                    'description': 'Learn React, Vue, or Angular. Master component-based architecture and state management.',
                    'duration': '3-4 months'
                },
                {
                    'title': 'Backend Development',
                    'description': 'Learn Node.js, Express, or Django. Understand server-side rendering and API development.',
                    'duration': '3-4 months'
                },
                {
                    'title': 'Database & Authentication',
                    'description': 'Master MongoDB or PostgreSQL, user authentication, authorization, and security best practices.',
                    'duration': '2-3 months'
                },
                {
                    'title': 'Deployment & Optimization',
                    'description': 'Learn hosting (Netlify, Vercel, AWS), performance optimization, SEO, and responsive design.',
                    'duration': '2-3 months'
                }
            ],
            'resources': [
                {'name': 'MDN Web Docs', 'url': 'https://developer.mozilla.org/'},
                {'name': 'freeCodeCamp', 'url': 'https://www.freecodecamp.org/'},
                {'name': 'Frontend Mentor', 'url': 'https://www.frontendmentor.io/'},
                {'name': 'Web.dev', 'url': 'https://web.dev/learn'},
                {'name': 'The Odin Project', 'url': 'https://www.theodinproject.com/'}
            ],
            'companies': [
                {'name': 'Shopify', 'type': 'E-commerce Platform', 'url': 'https://www.shopify.com/careers'},
                {'name': 'Airbnb', 'type': 'Travel/Hospitality', 'url': 'https://careers.airbnb.com/'},
                {'name': 'Stripe', 'type': 'Fintech/Payments', 'url': 'https://stripe.com/jobs'},
                {'name': 'Figma', 'type': 'Design Tools', 'url': 'https://www.figma.com/careers/'},
                {'name': 'Vercel', 'type': 'Web Infrastructure', 'url': 'https://vercel.com/careers'},
                {'name': 'Netlify', 'type': 'Web Infrastructure', 'url': 'https://www.netlify.com/careers/'},
                {'name': 'Squarespace', 'type': 'Website Builder', 'url': 'https://www.squarespace.com/careers'},
                {'name': 'WordPress/Automattic', 'type': 'CMS', 'url': 'https://automattic.com/work-with-us/'},
                {'name': 'PayPal', 'type': 'Fintech', 'url': 'https://www.paypal.com/careers'},
                {'name': 'Zomato', 'type': 'Indian Food-tech', 'url': 'https://www.zomato.com/careers'},
                {'name': 'CRED', 'type': 'Indian Fintech', 'url': 'https://careers.cred.club/'},
                {'name': 'Dream11', 'type': 'Indian Gaming', 'url': 'https://www.dream11.com/about-us/careers'}
            ]
        }
    }
    
    # Return roadmap for the role, or a default message if not found
    return roadmaps.get(role, {
        'steps': [
            {
                'title': 'Research Your Role',
                'description': 'Learn about the specific requirements and skills needed for this position.',
                'duration': 'Ongoing'
            }
        ],
        'resources': [
            {'name': 'LinkedIn Learning', 'url': 'https://www.linkedin.com/learning/'},
            {'name': 'Coursera', 'url': 'https://www.coursera.org/'},
            {'name': 'Udemy', 'url': 'https://www.udemy.com/'}
        ],
        'companies': [
            {'name': 'LinkedIn', 'type': 'Professional Network', 'url': 'https://www.linkedin.com/jobs/'},
            {'name': 'Indeed', 'type': 'Job Portal', 'url': 'https://www.indeed.com/'},
            {'name': 'Naukri.com', 'type': 'Indian Job Portal', 'url': 'https://www.naukri.com/'}
        ]
    })

@app.route('/download_report')
def download_report():
    """
    Generate and download a PDF report of the last prediction.
    Uses ReportLab to create a professional PDF document.
    """
    if not last_prediction:
        return "No prediction available. Please make a prediction first.", 400
    
    # Generate PDF report
    pdf_buffer = generate_pdf_report(last_prediction)
    
    # Send PDF file to user
    return send_file(
        pdf_buffer,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f'job_prediction_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
    )

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Job Role Predictor AI - Enhanced Version")
    print("="*60)
    print(f"\n✅ Loaded {len(label_encoder.classes_)} job roles:")
    for role in label_encoder.classes_:
        print(f"   • {role}")
    print("\n" + "="*60)
    print("🌐 Server starting...")
    print("   Open your browser and visit: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)