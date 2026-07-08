import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from PIL import Image
import time
import google.generativeai as genai
from typing import List, Dict
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configure upload and result folders
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# Ensure the upload and result directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Updated Google Gemini AI Configuration with new API key
GEMINI_API_KEY = "AIzaSyBxr1UigbmPQ-ZGt_jiD2Cv2rDHyj-EdrA"
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Gemini model with updated model name (as per September 2025 updates)
try:
    # Use gemini-2.5-flash-lite instead of deprecated gemini-pro
    gemini_model = genai.GenerativeModel('gemini-2.5-flash-lite')
    logger.info("AI model (gemini-2.5-flash-lite) initialized successfully!")
except Exception as e:
    logger.error(f"Error initializing Gemini: {e}")
    try:
        # Fallback to gemini-1.5-flash if available
        gemini_model = genai.GenerativeModel('gemini-1.5-flash')
        logger.info("Fallback: AI model (gemini-1.5-flash) initialized successfully!")
    except Exception as fallback_e:
        logger.error(f"Fallback model also failed: {fallback_e}")
        gemini_model = None

# Load the YOLO model
MODEL_PATH = "best.pt"
try:
    model = YOLO(MODEL_PATH)
    logger.info("YOLO model loaded successfully!")
except Exception as e:
    logger.error(f"Error loading YOLO model: {e}")
    model = None

# PCB Defect Knowledge Base (Enhanced with more technical details)
PCB_DEFECT_KNOWLEDGE = {
    "short": {
        "description": "Unintended electrical connection between two conductors",
        "causes": ["Excess solder bridging adjacent tracks", "Contamination during assembly", "Over-etching of copper traces", "Solder paste spreading", "Component misalignment"],
        "solutions": ["Use solder mask properly", "Improve AOI inspection", "Control solder paste volume", "Clean manufacturing environment", "Optimize reflow profile"],
        "severity": "High",
        "impact": "Can cause short circuits, component damage, and complete functional failure",
        "repair_cost": "High - May require track cutting and jumper wire installation"
    },
    "open": {
        "description": "Break in circuit preventing current flow", 
        "causes": ["Incomplete soldering", "Damaged traces during handling", "Under-etching", "Drill damage", "Thermal stress cracking"],
        "solutions": ["Reflow soldering process", "Trace repair with jumper wire", "Improve etching process", "Better handling procedures", "Stress relief design"],
        "severity": "High",
        "impact": "Complete loss of functionality in affected circuit paths",
        "repair_cost": "Medium - Jumper wire or conductive ink repair"
    },
    "missing_hole": {
        "description": "Drilled hole is absent where it should be present",
        "causes": ["Drilling machine malfunction", "Incorrect drill program", "Tool wear", "Programming errors", "File corruption"],
        "solutions": ["Verify drill programs before production", "Regular tool maintenance", "Post-drilling inspection", "Backup drilling stations", "Automated drill verification"],
        "severity": "Medium",
        "impact": "Component mounting issues, assembly delays",
        "repair_cost": "Low - Manual drilling required"
    },
    "mouse_bite": {
        "description": "Small notches or indentations at PCB edges from panel separation",
        "causes": ["Incomplete breakaway tab separation", "Poor routing quality", "Dull routing tools", "Improper panel design"],
        "solutions": ["Optimize routing parameters", "Use proper breakaway design", "Regular tool maintenance", "Post-processing cleanup", "V-scoring alternatives"],
        "severity": "Low",
        "impact": "Cosmetic issues, potential mechanical stress points",
        "repair_cost": "Very Low - Filing or sanding"
    },
    "spur": {
        "description": "Unwanted copper protrusions extending from traces",
        "causes": ["Over-etching", "Photoresist mask misalignment", "Chemical residue", "Poor artwork quality", "Etchant agitation issues"],
        "solutions": ["Control etching time precisely", "Improve mask alignment", "Enhanced cleaning process", "Better artwork preparation", "Process monitoring"],
        "severity": "Medium",
        "impact": "Risk of short circuits with adjacent traces",
        "repair_cost": "Low - Mechanical removal or chemical etching"
    },
    "spurious_copper": {
        "description": "Unwanted copper areas that should have been etched away",
        "causes": ["Under-etching", "Etch resist defects", "Chemical imbalance", "Inadequate agitation", "Temperature variations"],
        "solutions": ["Increase etch time", "Improve resist quality", "Monitor etch chemistry", "Better process control", "Temperature stabilization"],
        "severity": "High",
        "impact": "Potential short circuits, interference with circuit operation",
        "repair_cost": "Medium - Chemical or mechanical removal required"
    }
}

class PCBDefectExplainerGemini:
    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        genai.configure(api_key=gemini_api_key)
        
        # Try to initialize with the latest model first
        try:
            self.model = genai.GenerativeModel('gemini-2.5-flash-lite')
            self.model_name = 'gemini-2.5-flash-lite'
        except Exception as e:
            logger.warning(f"Could not initialize gemini-2.5-flash-lite: {e}")
            try:
                self.model = genai.GenerativeModel('gemini-1.5-flash')
                self.model_name = 'gemini-1.5-flash'
            except Exception as fallback_e:
                logger.error(f"Could not initialize fallback model: {fallback_e}")
                self.model = None
                self.model_name = None
        
        # Enhanced generation parameters for technical responses
        self.generation_config = genai.types.GenerationConfig(
            candidate_count=1,
            temperature=0.2,  # Even lower temperature for more consistent technical responses
            max_output_tokens=1500,  # Increased token limit
            top_p=0.8,
            top_k=40
        )
    
    def get_defect_explanation(self, defect_types: List[str], confidence_scores: List[float]) -> Dict:
        """Generate AI-powered explanation for detected defects with enhanced error handling"""
        try:
            if not self.model:
                logger.warning("Gemini model not available, using fallback explanation")
                return self._get_fallback_explanation(defect_types)
            
            # Prepare context from knowledge base
            context = self._prepare_context(defect_types)
            
            # Create prompt for Gemini
            prompt = self._create_analysis_prompt(defect_types, confidence_scores, context)
            
            # Get Gemini response with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = self.model.generate_content(
                        prompt,
                        generation_config=self.generation_config
                    )
                    
                    if response and response.text:
                        ai_analysis = response.text
                        break
                    else:
                        logger.warning(f"Empty response from AI AGENT on attempt {attempt + 1}")
                        if attempt == max_retries - 1:
                            raise Exception("Received empty response from AI AGENT")
                        
                except Exception as retry_e:
                    logger.warning(f"Attempt {attempt + 1} failed: {retry_e}")
                    if attempt == max_retries - 1:
                        raise retry_e
                    time.sleep(1)  # Brief delay before retry
            
            return {
                "ai_analysis": ai_analysis,
                "defect_details": self._get_defect_details(defect_types),
                "severity_assessment": self._assess_severity(defect_types),
                "recommended_actions": self._get_recommended_actions(defect_types),
                "prevention_strategies": self._get_prevention_strategies(defect_types),
                "model_used": self.model_name,
                "analysis_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            
        except Exception as e:
            logger.error(f"Error generating Gemini explanation: {e}")
            return self._get_fallback_explanation(defect_types)
    
    def _prepare_context(self, defect_types: List[str]) -> str:
        """Prepare enhanced context from knowledge base"""
        context = "=== ENHANCED PCB DEFECT KNOWLEDGE BASE ===\n\n"
        for defect in defect_types:
            defect_lower = defect.lower().replace(" ", "_")
            if defect_lower in PCB_DEFECT_KNOWLEDGE:
                info = PCB_DEFECT_KNOWLEDGE[defect_lower]
                context += f"DEFECT TYPE: {defect.upper()}\n"
                context += f"Technical Description: {info['description']}\n"
                context += f"Root Causes: {', '.join(info['causes'])}\n"
                context += f"Remediation Solutions: {', '.join(info['solutions'])}\n"
                context += f"Severity Classification: {info['severity']}\n"
                context += f"Business Impact: {info['impact']}\n"
                context += f"Estimated Repair Cost: {info.get('repair_cost', 'Variable')}\n\n"
        return context
    
    def _create_analysis_prompt(self, defect_types: List[str], confidence_scores: List[float], context: str) -> str:
        """Create enhanced analysis prompt for AI AGENT"""
        defects_with_confidence = [f"{defect} (Detection Confidence: {conf:.1f}%)" for defect, conf in zip(defect_types, confidence_scores)]
        
        prompt = f"""You are a Senior PCB Manufacturing Quality Assurance Engineer with 20+ years of experience in electronics manufacturing and defect analysis. You specialize in automated optical inspection (AOI) systems and have extensive knowledge of IPC standards.

🔍 DETECTED DEFECTS FROM AUTOMATED INSPECTION:
{chr(10).join(['• ' + d for d in defects_with_confidence])}

📚 TECHNICAL KNOWLEDGE BASE:
{context}

Please provide a comprehensive technical analysis following this structured format:

## 🛠️ DEFECT ANALYSIS & CHARACTERIZATION
For each detected defect, provide:
- Technical definition and visual characteristics
- Electrical impact on circuit functionality
- Manufacturing stage where defect likely occurred
- Interaction effects between multiple defects (if applicable)

## 🔍 ROOT CAUSE ANALYSIS
Analyze the manufacturing process failures:
- Primary process parameters that led to each defect
- Equipment or tooling issues
- Material quality factors
- Environmental conditions
- Human factors in the production line

## ⚡ ELECTRICAL & FUNCTIONAL IMPACT
Assess the impact on PCB performance:
- Signal integrity effects
- Power distribution implications  
- Thermal considerations
- Long-term reliability risks
- End-product functionality degradation

## 🔧 IMMEDIATE REPAIR PROCEDURES
Provide step-by-step remediation:
1. Required tools, materials, and safety equipment
2. Detailed repair procedures following IPC standards
3. Quality verification and testing methods
4. Acceptance criteria post-repair

## 🛡️ PROCESS IMPROVEMENT RECOMMENDATIONS
Manufacturing process enhancements:
1. Specific process parameter adjustments
2. Enhanced quality control checkpoints
3. Preventive maintenance schedules
4. Operator training requirements
5. Equipment calibration procedures

## 📊 SEVERITY & PRIORITY ASSESSMENT
- Critical path analysis
- Risk priority number calculation
- Recommended response timeline
- Resource allocation suggestions

## 💼 MANAGEMENT ACTION ITEMS
- Immediate production decisions
- Investigation requirements
- Documentation needs
- Supplier notifications (if applicable)

Format your response with clear technical language, specific parameter values where applicable, and actionable recommendations that can be immediately implemented in a production environment. Reference relevant IPC standards where appropriate.
"""
        return prompt
    
    def chat_response(self, message: str, context: str = "") -> str:
        """Generate contextual chat response using Gemini with enhanced error handling"""
        try:
            if not self.model:
                return "I apologize, but AI AGENT is currently unavailable. Please check the API configuration and try again."
            
            chat_prompt = f"""You are a world-class PCB manufacturing and quality control expert with deep expertise in:
- Advanced PCB design and fabrication processes
- Automated Optical Inspection (AOI) and X-ray inspection systems
- IPC standards (IPC-A-600, IPC-2221, IPC-6012, etc.)
- Surface Mount Technology (SMT) and Through-Hole assembly
- Defect analysis, failure analysis, and reliability engineering
- Statistical process control and yield optimization
- Manufacturing equipment operation and maintenance

Current Context: {context}

User Question: {message}

Provide a detailed, technically accurate response with:
- Specific industry standards and best practices
- Practical implementation guidance
- Real-world examples and case studies
- Quantitative data and specifications where relevant
- Step-by-step procedures when applicable

Keep your response professional, technically sound, and immediately actionable.
"""
            
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    response = self.model.generate_content(
                        chat_prompt,
                        generation_config=self.generation_config
                    )
                    
                    if response and response.text:
                        return response.text
                    else:
                        if attempt == max_retries - 1:
                            return "I received an empty response. Please try rephrasing your question."
                        
                except Exception as retry_e:
                    logger.warning(f"Chat attempt {attempt + 1} failed: {retry_e}")
                    if attempt == max_retries - 1:
                        raise retry_e
                    time.sleep(0.5)
            
        except Exception as e:
            logger.error(f"Error generating chat response: {e}")
            return f"I apologize, but I'm experiencing technical difficulties: {str(e)}. Please try rephrasing your question or check back in a moment."
    
    def _get_defect_details(self, defect_types: List[str]) -> List[Dict]:
        """Get structured defect details with enhanced information"""
        details = []
        for defect in defect_types:
            defect_lower = defect.lower().replace(" ", "_")
            if defect_lower in PCB_DEFECT_KNOWLEDGE:
                info = PCB_DEFECT_KNOWLEDGE[defect_lower]
                details.append({
                    "name": defect,
                    "description": info["description"],
                    "causes": info["causes"],
                    "solutions": info["solutions"],
                    "severity": info["severity"],
                    "impact": info["impact"],
                    "repair_cost": info.get("repair_cost", "Variable"),
                    "prevention_difficulty": self._get_prevention_difficulty(defect_lower)
                })
        return details
    
    def _get_prevention_difficulty(self, defect_type: str) -> str:
        """Assess prevention difficulty for different defect types"""
        difficulty_map = {
            "short": "Medium - Requires process control",
            "open": "Medium - Multiple potential causes",
            "missing_hole": "Low - Process verification",
            "mouse_bite": "Low - Tooling maintenance", 
            "spur": "High - Multiple process variables",
            "spurious_copper": "High - Complex chemistry control"
        }
        return difficulty_map.get(defect_type, "Unknown")
    
    def _assess_severity(self, defect_types: List[str]) -> str:
        """Enhanced severity assessment with more granular classification"""
        severity_levels = []
        high_count = 0
        medium_count = 0
        
        for defect in defect_types:
            defect_lower = defect.lower().replace(" ", "_")
            if defect_lower in PCB_DEFECT_KNOWLEDGE:
                severity = PCB_DEFECT_KNOWLEDGE[defect_lower]["severity"]
                severity_levels.append(severity)
                if severity == "High":
                    high_count += 1
                elif severity == "Medium":
                    medium_count += 1
        
        if high_count >= 2:
            return "🚨 CRITICAL - Multiple high-severity defects detected. STOP PRODUCTION immediately and investigate root causes."
        elif high_count == 1:
            return "🚨 HIGH PRIORITY - Critical defect detected. Immediate corrective action required within 2 hours."
        elif medium_count >= 3:
            return "⚠️ ELEVATED RISK - Multiple medium-severity defects indicate systemic process issues. Schedule investigation within 8 hours."
        elif medium_count >= 1:
            return "⚠️ MODERATE - Medium-severity defects detected. Schedule repair within 24 hours and monitor trends."
        else:
            return "ℹ️ LOW IMPACT - Minor cosmetic defects. Address during next scheduled maintenance cycle."
    
    def _get_recommended_actions(self, defect_types: List[str]) -> List[str]:
        """Get prioritized recommended actions with enhanced specificity"""
        actions = set()
        for defect in defect_types:
            defect_lower = defect.lower().replace(" ", "_")
            if defect_lower in PCB_DEFECT_KNOWLEDGE:
                actions.update(PCB_DEFECT_KNOWLEDGE[defect_lower]["solutions"])
                # Add defect-specific enhanced actions
                if defect_lower == "spurious_copper":
                    actions.add("Implement real-time etch chemistry monitoring")
                    actions.add("Calibrate etch tank temperature control")
                elif defect_lower == "short":
                    actions.add("Perform solder paste stencil inspection")
                    actions.add("Review reflow profile thermal gradients")
        return sorted(list(actions))
    
    def _get_prevention_strategies(self, defect_types: List[str]) -> List[str]:
        """Get enhanced prevention strategies"""
        strategies = []
        defect_categories = set()
        
        for defect in defect_types:
            defect_lower = defect.lower().replace(" ", "_")
            defect_categories.add(defect_lower)
            
        # Category-based prevention strategies
        if any(d in defect_categories for d in ["short", "spurious_copper", "spur"]):
            strategies.extend([
                "Implement Statistical Process Control (SPC) for etch process parameters",
                "Install real-time chemical composition monitoring systems",
                "Establish daily etch tank performance verification procedures"
            ])
            
        if any(d in defect_categories for d in ["open", "missing_hole"]):
            strategies.extend([
                "Enhance drill program verification and backup procedures",
                "Implement automated post-drilling inspection systems",
                "Establish predictive maintenance for drilling equipment"
            ])
            
        # Universal strategies
        strategies.extend([
            "Deploy advanced AOI systems with machine learning defect recognition",
            "Implement operator certification and recertification programs",
            "Establish supplier quality agreements with incoming material inspection",
            "Create real-time production dashboard for process monitoring"
        ])
        
        return list(set(strategies))  # Remove duplicates
    
    def _get_fallback_explanation(self, defect_types: List[str]) -> Dict:
        """Enhanced fallback explanation when AI AGENT is unavailable"""
        return {
            "ai_analysis": f"🤖 **Automated Analysis Report** - Detected {len(defect_types)} defect type(s): **{', '.join(defect_types)}**.\n\n⚠️ **Note:** Advanced AI analysis is temporarily unavailable. The detailed technical information below provides comprehensive guidance based on industry standards and best practices. For immediate assistance, consult your quality control supervisor or refer to IPC-A-600 acceptability standards.\n\n**Recommendation:** Re-run analysis when AI services are restored for enhanced root cause analysis and customized remediation procedures.",
            "defect_details": self._get_defect_details(defect_types),
            "severity_assessment": self._assess_severity(defect_types),
            "recommended_actions": self._get_recommended_actions(defect_types),
            "prevention_strategies": self._get_prevention_strategies(defect_types),
            "model_used": "Fallback Mode",
            "analysis_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "fallback_notice": "This analysis uses built-in knowledge base. Enhanced AI analysis will be available when services are restored."
        }

# Initialize Gemini AI explainer with updated API key
ai_explainer = PCBDefectExplainerGemini(GEMINI_API_KEY)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            logger.info("POST request received for defect analysis")
            
            if model is None:
                logger.error("YOLO model not loaded")
                return jsonify({"error": "YOLO model not loaded. Please check the model path and ensure the best.pt file is available."}), 500
            
            if 'file' not in request.files:
                logger.warning("No file in request")
                return jsonify({"error": "No file part in the request"}), 400
            
            file = request.files['file']
            logger.info(f"File received: {file.filename}")
            
            if file.filename == '':
                return jsonify({"error": "No file selected"}), 400
            
            # Enhanced file validation
            allowed_extensions = {'png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff', 'tif'}
            file_ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''
            
            if not file_ext in allowed_extensions:
                return jsonify({"error": f"Invalid file format '{file_ext}'. Please upload images with extensions: {', '.join(allowed_extensions)}"}), 400
            
            # File size validation (10MB limit)
            file.seek(0, os.SEEK_END)
            file_size = file.tell()
            file.seek(0)
            
            if file_size > 10 * 1024 * 1024:  # 10MB limit
                return jsonify({"error": "File size too large. Please upload images smaller than 10MB."}), 400
            
            # Process file
            filename = secure_filename(file.filename)
            timestamp = str(int(time.time()))
            name, ext = os.path.splitext(filename)
            unique_filename = f"{name}_{timestamp}{ext}"
            
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            logger.info(f"File saved to: {filepath}")
            
            # Validate image
            try:
                with Image.open(filepath) as img:
                    width, height = img.size
                    resolution = f"{width}x{height}"
                    
                    # Check minimum resolution
                    if width < 100 or height < 100:
                        os.remove(filepath)  # Clean up
                        return jsonify({"error": "Image resolution too low. Minimum 100x100 pixels required."}), 400
                        
            except Exception as img_e:
                logger.error(f"Invalid image file: {img_e}")
                if os.path.exists(filepath):
                    os.remove(filepath)  # Clean up
                return jsonify({"error": "Invalid or corrupted image file."}), 400
            
            # Process with YOLO
            start_time = time.time()
            logger.info("Starting YOLO inference")
            results = model(filepath, conf=0.25)  # Added confidence threshold
            
            # Save result with enhanced error handling
            result_filename = f"result_{unique_filename}"
            result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
            
            try:
                annotated_img = results[0].plot()
                Image.fromarray(annotated_img[..., ::-1]).save(result_path)
                logger.info(f"Result saved to: {result_path}")
            except Exception as save_e:
                logger.error(f"Error saving result image: {save_e}")
                # Continue without failing completely
            
            processing_time = round(time.time() - start_time, 2)
            
            # Analyze defects with enhanced extraction
            defects_found = len(results[0].boxes) if results[0].boxes is not None else 0
            confidence = 0
            defect_types = []
            confidence_scores = []
            
            if defects_found > 0:
                confidence = round(float(results[0].boxes.conf.mean().item()) * 100, 2)
                
                # Extract defect types and confidence scores
                for i in range(len(results[0].boxes)):
                    class_id = int(results[0].boxes.cls[i].item())
                    conf_score = float(results[0].boxes.conf[i].item()) * 100
                    
                    # Map class_id to defect name
                    defect_name = model.names.get(class_id, f"unknown_defect_{class_id}")
                    
                    defect_types.append(defect_name)
                    confidence_scores.append(conf_score)
                
                logger.info(f"Detected {defects_found} defects: {defect_types}")
            
            # Get enhanced Gemini AI analysis
            ai_explanation = None
            if defects_found > 0:
                logger.info("Generating enhanced AI AGENT analysis...")
                ai_explanation = ai_explainer.get_defect_explanation(defect_types, confidence_scores)
                logger.info("Enhanced AI AGENT analysis completed")

            response_data = {
                "original": unique_filename,
                "result": result_filename if os.path.exists(result_path) else None,
                "defects_found": defects_found,
                "confidence": confidence,
                "processing_time": processing_time,
                "resolution": resolution,
                "file_size_mb": round(file_size / (1024 * 1024), 2),
                "defect_types": defect_types,
                "confidence_scores": confidence_scores,
                "ai_explanation": ai_explanation,
                "analysis_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model_info": {
                    "yolo_model": MODEL_PATH,
                    "gemini_model": ai_explainer.model_name if ai_explainer.model_name else "Unavailable"
                },
                "error": None
            }
            
            logger.info(f"Analysis completed successfully - {defects_found} defects found")
            return jsonify(response_data)
                
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"Error processing image: {str(e)}"}), 500
    
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Enhanced endpoint for AI AGENT chat functionality"""
    try:
        data = request.json
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({"error": "No message provided"}), 400
        
        if len(message) > 1000:  # Message length validation
            return jsonify({"error": "Message too long. Please limit to 1000 characters."}), 400
        
        if not ai_explainer.model:
            return jsonify({
                "error": "AI AGENT is currently unavailable. Please check the API configuration.",
                "suggestion": "Try again in a few moments, or contact support if the issue persists."
            }), 503
        
        logger.info(f"Chat message received: {message[:50]}...")  # Log first 50 chars
        
        # Generate response using enhanced Gemini
        response_text = ai_explainer.chat_response(message)
        
        logger.info(f"Gemini response generated: {len(response_text)} characters")
        
        return jsonify({
            "response": response_text,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": ai_explainer.model_name
        })
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": f"Chat service temporarily unavailable: {str(e)}",
            "suggestion": "Please try again in a moment."
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Enhanced health check endpoint with detailed system status"""
    try:
        # Test Gemini AI connectivity
        gemini_status = "available"
        gemini_model_name = None
        
        if ai_explainer.model:
            try:
                # Quick test call
                test_response = ai_explainer.model.generate_content(
                    "Test connection", 
                    generation_config=genai.types.GenerationConfig(
                        max_output_tokens=10,
                        temperature=0
                    )
                )
                if test_response and test_response.text:
                    gemini_status = "operational"
                    gemini_model_name = ai_explainer.model_name
                else:
                    gemini_status = "connected_but_not_responding"
            except Exception as test_e:
                gemini_status = f"error: {str(test_e)}"
        else:
            gemini_status = "not_initialized"
        
        return jsonify({
            "status": "healthy",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "services": {
                "yolo_model": {
                    "status": "loaded" if model else "not_loaded",
                    "model_path": MODEL_PATH,
                    "classes": len(model.names) if model else 0
                },
                "gemini_ai": {
                    "status": gemini_status,
                    "model_name": gemini_model_name,
                    "api_key_configured": "yes" if GEMINI_API_KEY else "no",
                    "api_key_prefix": GEMINI_API_KEY[:8] + "..." if GEMINI_API_KEY else None
                }
            },
            "directories": {
                "upload_folder": {
                    "path": UPLOAD_FOLDER,
                    "exists": os.path.exists(UPLOAD_FOLDER),
                    "writable": os.access(UPLOAD_FOLDER, os.W_OK) if os.path.exists(UPLOAD_FOLDER) else False
                },
                "result_folder": {
                    "path": RESULT_FOLDER,
                    "exists": os.path.exists(RESULT_FOLDER),
                    "writable": os.access(RESULT_FOLDER, os.W_OK) if os.path.exists(RESULT_FOLDER) else False
                }
            }
        })
        
    except Exception as e:
        return jsonify({
            "status": "unhealthy",
            "error": str(e),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }), 500

@app.route('/api-test', methods=['GET'])
def api_test():
    """Test endpoint specifically for Gemini API functionality"""
    try:
        if not ai_explainer.model:
            return jsonify({
                "gemini_status": "Model not initialized",
                "api_key_status": "Configured" if GEMINI_API_KEY else "Missing",
                "error": "Gemini model failed to initialize"
            }), 500
        
        # Test with a simple prompt
        test_prompt = "Briefly explain what PCB defect analysis involves."
        start_time = time.time()
        
        response = ai_explainer.model.generate_content(
            test_prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=100,
                temperature=0.3
            )
        )
        
        response_time = round(time.time() - start_time, 2)
        
        return jsonify({
            "gemini_status": "Operational",
            "model_name": ai_explainer.model_name,
            "response_time_seconds": response_time,
            "test_response_length": len(response.text) if response.text else 0,
            "test_successful": bool(response and response.text),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        })
        
    except Exception as e:
        return jsonify({
            "gemini_status": "Error",
            "error_details": str(e),
            "api_key_configured": bool(GEMINI_API_KEY),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }), 500

if __name__ == '__main__':
    logger.info("Starting PCB Defect Analysis Application")
    logger.info(f"YOLO Model: {'Loaded' if model else 'Not Loaded'}")
    logger.info(f"AI AGENT: {'Available' if ai_explainer.model else 'Not Available'}")
    app.run(debug=True, host='0.0.0.0', port=5000)
