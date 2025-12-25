from flask import Flask, jsonify, render_template, request, redirect, url_for
import mysql.connector
import os
from werkzeug.utils import secure_filename
from analysis import analyze_preprocessed_cavity
import json 
import logging
import shutil

app = Flask(__name__)

# --- AYARLAR ---
UPLOAD_FOLDER = 'static/uploads'
ANALYZED_FOLDER = 'static/uploads/analyzed'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['ANALYZED_FOLDER'] = ANALYZED_FOLDER
app.config['MASTER_STL_FILE'] = os.path.join(UPLOAD_FOLDER, 'Master.stl')

# KlasÃ¶rleri oluÅŸtur
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ANALYZED_FOLDER, exist_ok=True)

# Logging ayarÄ±
logging.basicConfig(level=logging.INFO)

# ---------------------- MySQL BAÄžLANTISI ----------------------
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="root",
        database="dentalanalysis"
    )

# ---------------------- ROTALAR ----------------------

@app.route("/students")
def list_students():
    """Ã–ÄŸrenci listesi."""
    db = get_db_connection()
    cursor = db.cursor(dictionary=True)
    cursor.execute("SELECT * FROM student_list")
    students = cursor.fetchall()
    cursor.close()
    db.close()
    return render_template("students.html", students=students)

@app.route('/')
def index():
    """Dosya yÃ¼kleme ekranÄ±."""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Yeni analiz iÅŸlemi - analyzed klasÃ¶rÃ¼ndeki dosyayÄ± kullanÄ±r."""
    db = get_db_connection()
    cursor = db.cursor(dictionary=True)
    
    try:
        # Form verilerini al
        student_name = request.form.get("student_name", "").strip()
        student_lastname = request.form.get("student_lastname", "").strip()
        student_no = request.form.get("student_no", "").strip()
        file = request.files.get("stl_file")

        if not file or file.filename == "":
            return "LÃ¼tfen STL dosyasÄ± seÃ§in."

        if not student_name or not student_lastname or not student_no:
            return "LÃ¼tfen tÃ¼m bilgileri doldurun."

        student_id = f"{student_no}_{student_name}_{student_lastname}_{file.filename}"

        # 1. ORÄ°JÄ°NAL DosyayÄ± Kaydet (static/uploads/...)
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # VeritabanÄ±na kaydedilecek yol (uploads/dosya.stl)
        db_relative_path = os.path.join('uploads', filename).replace("\\", "/")
        
        cursor.execute("""
            INSERT INTO student_list (studentID, studentName, studentLastname, studentNo, stlFile)
            VALUES (%s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE 
                studentName=%s, studentLastname=%s, studentNo=%s, stlFile=%s
        """, (
            student_id, student_name, student_lastname, student_no, db_relative_path,
            student_name, student_lastname, student_no, db_relative_path
        ))

        # 2. ANALÄ°ZÄ° BAÅžLAT - Analyzed klasÃ¶rÃ¼ndeki dosyayÄ± kullan
        analyzed_filename = filename  # AynÄ± isimle analyzed klasÃ¶rÃ¼nde
        analyzed_file_path = os.path.join(app.config['ANALYZED_FOLDER'], analyzed_filename)
        
        # EÄŸer analyzed dosyasÄ± yoksa, orijinal dosyayÄ± kopyala
        if not os.path.exists(analyzed_file_path):
            shutil.copy2(filepath, analyzed_file_path)
            logging.info(f"Orijinal dosya analyzed klasÃ¶rÃ¼ne kopyalandÄ±: {analyzed_filename}")

        # Analyzed dosyasÄ±nÄ± ve Master dosyasÄ±nÄ± kullanarak analiz yap
        result = analyze_preprocessed_cavity(analyzed_file_path, app.config['MASTER_STL_FILE'])

        if "error" in result:
            return f"Analiz hatasÄ±: {result['error']}"

        scores_dict = result.get("scores", {}) 
        final_score = result.get("final_score_100", 0)

        # 3. GÃ–RSELLEÅžTÄ°RME YOLUNU AYARLA
        visual_stl_path = os.path.join('uploads', 'analyzed', analyzed_filename).replace("\\", "/")
        
        # 4. RENKLÄ° MESH YOLUNU AYARLA
        colored_mesh_path = None
        cavity_mesh_path = None
        if result.get("colored_mesh_path"):
            colored_filename = os.path.basename(result["colored_mesh_path"])
            colored_mesh_path = os.path.join('uploads', 'analyzed', colored_filename).replace("\\", "/")
        
        if result.get("cavity_mesh_path"):
            cavity_filename = os.path.basename(result["cavity_mesh_path"])
            cavity_mesh_path = os.path.join('uploads', 'analyzed', cavity_filename).replace("\\", "/")
        # 5. PUANLARI KAYDET
        sql_query = """
            INSERT INTO cavity_scores (
                studentID, outline_form, mesial_isthmus_width, distal_isthmus_width, buccal_lingual_width, 
                buccal_lingual_width_rate, mesio_distal_width, mesio_distal_width_rate, mesial_marginal_ridge_width, 
                mesial_marginal_ridge_width_rate, distal_marginal_ridge_width, distal_marginal_ridge_width_rate, 
                cavity_depth, smoothness, outline_form_score, mesial_isthmus_width_score, distal_isthmus_width_score, 
                buccal_lingual_width_score, buccal_lingual_width_rate_score, mesio_distal_width_score, 
                mesio_distal_width_rate_score, mesial_marginal_ridge_width_score, mesial_marginal_ridge_width_rate_score, 
                distal_marginal_ridge_width_score, distal_marginal_ridge_width_rate_score, cavity_depth_score, 
                smoothness_score, score
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE 
                outline_form=%s, mesial_isthmus_width=%s, distal_isthmus_width=%s, buccal_lingual_width=%s, 
                buccal_lingual_width_rate=%s, mesio_distal_width=%s, mesio_distal_width_rate=%s, 
                mesial_marginal_ridge_width=%s, mesial_marginal_ridge_width_rate=%s, distal_marginal_ridge_width=%s, 
                distal_marginal_ridge_width_rate=%s, cavity_depth=%s, smoothness=%s, outline_form_score=%s, 
                mesial_isthmus_width_score=%s, distal_isthmus_width_score=%s, buccal_lingual_width_score=%s, 
                buccal_lingual_width_rate_score=%s, mesio_distal_width_score=%s, mesio_distal_width_rate_score=%s, 
                mesial_marginal_ridge_width_score=%s, mesial_marginal_ridge_width_rate_score=%s, 
                distal_marginal_ridge_width_score=%s, distal_marginal_ridge_width_rate_score=%s, 
                cavity_depth_score=%s, smoothness_score=%s, score=%s
        """
        
        params_vals = (
            result.get("outline_form", 0), result.get("mesial_isthmus_width", 0), 
            result.get("distal_isthmus_width", 0), result.get("buccal_lingual_width", 0), 
            result.get("buccal_lingual_width_rate", 0), result.get("mesio_distal_width", 0), 
            result.get("mesio_distal_width_rate", 0), result.get("mesial_marginal_ridge_width", 0), 
            result.get("mesial_marginal_ridge_width_rate", 0), result.get("distal_marginal_ridge_width", 0), 
            result.get("distal_marginal_ridge_width_rate", 0), result.get("cavity_depth", 0), 
            result.get("smoothness", 0), scores_dict.get("outline_form_score", 0), 
            scores_dict.get("mesial_isthmus_width_score", 0), scores_dict.get("distal_isthmus_width_score", 0), 
            scores_dict.get("buccal_lingual_width_score", 0), scores_dict.get("buccal_lingual_width_rate_score", 0), 
            scores_dict.get("mesio_distal_width_score", 0), scores_dict.get("mesio_distal_width_rate_score", 0), 
            scores_dict.get("mesial_marginal_ridge_width_score", 0), 
            scores_dict.get("mesial_marginal_ridge_width_rate_score", 0), 
            scores_dict.get("distal_marginal_ridge_width_score", 0), 
            scores_dict.get("distal_marginal_ridge_width_rate_score", 0), 
            scores_dict.get("cavity_depth_score", 0), scores_dict.get("smoothness_score", 0), 
            final_score
        )
        
        cursor.execute(sql_query, (student_id,) + params_vals + params_vals)
        db.commit()

        # Bilgileri tekrar Ã§ek
        cursor.execute("SELECT * FROM student_list WHERE studentID = %s", (student_id,))
        student = cursor.fetchone()
        cursor.execute("SELECT * FROM cavity_scores WHERE studentID = %s", (student_id,))
        scores_data = cursor.fetchone() 

        return render_template(
            'result.html',
            student=student,
            scores=scores_data, 
            result_metrics=result, 
            scores_dict=scores_dict, 
            final_score=final_score, 
            master_stl_path=app.config['MASTER_STL_FILE'],
            student_stl_path=visual_stl_path,
            colored_mesh_path=colored_mesh_path,
            cavity_mesh_path=cavity_mesh_path
        )

    except Exception as e:
        db.rollback()
        import traceback
        traceback.print_exc()
        return f"Hata oluÅŸtu: {str(e)}"
    finally:
        cursor.close()
        db.close()

@app.route("/result/<student_id>")
def result_page(student_id):
    """GeÃ§miÅŸ sonuÃ§larÄ± gÃ¶rÃ¼ntÃ¼lerken analyzed klasÃ¶rÃ¼ndeki dosyayÄ± kullanÄ±r."""
    db = get_db_connection()
    cursor = db.cursor(dictionary=True)
    
    try:
        cursor.execute("SELECT * FROM student_list WHERE studentID = %s", (student_id,))
        student = cursor.fetchone()
        cursor.execute("SELECT * FROM cavity_scores WHERE studentID = %s", (student_id,))
        db_data = cursor.fetchone()

        if not student or not db_data: 
            return "KayÄ±t bulunamadÄ±."

        # Orijinal dosya adÄ±ndan analyzed dosya yolunu oluÅŸtur
        original_db_path = student['stlFile']
        base_filename = os.path.basename(original_db_path)
        analyzed_filename = base_filename  # AynÄ± isim
        analyzed_file_path = os.path.join(app.config['ANALYZED_FOLDER'], analyzed_filename)
        
        # Renkli mesh yollarÄ±nÄ± oluÅŸtur
        colored_mesh_path = None
        cavity_mesh_path = None
        colored_filename = base_filename.replace('.stl', '_colored.ply')
        cavity_filename = base_filename.replace('.stl', '_cavity.ply')
        colored_mesh_path = os.path.join('uploads', 'analyzed', colored_filename).replace("\\", "/")
        cavity_mesh_path = os.path.join('uploads', 'analyzed', cavity_filename).replace("\\", "/")

        # Analyzed dosyasÄ±nÄ± ve Master dosyasÄ±nÄ± kullanarak metrikleri hesapla
        if os.path.exists(analyzed_file_path):
            result = analyze_preprocessed_cavity(analyzed_file_path, app.config['MASTER_STL_FILE'])
            visual_stl_path = os.path.join('uploads', 'analyzed', analyzed_filename).replace("\\", "/")
        else:
            # EÄŸer analyzed dosyasÄ± yoksa, orijinali kullan ve uyarÄ± ver
            logging.warning(f"Analyzed dosyasÄ± bulunamadÄ±: {analyzed_file_path}")
            result = {
                "error": "Analyzed dosyasÄ± bulunamadÄ±",
                "scores": {},
                "final_score_100": 0,
                "landmarks": {}
            }
            visual_stl_path = original_db_path

        return render_template(
            "result.html", 
            student=student, 
            scores=db_data, 
            result_metrics=result, 
            scores_dict=result.get("scores", {}), 
            final_score=result.get('final_score_100', 0), 
            master_stl_path=app.config['MASTER_STL_FILE'],
            student_stl_path=visual_stl_path,
            colored_mesh_path=colored_mesh_path,
            cavity_mesh_path=cavity_mesh_path
        )
    except Exception as e:
        return f"Hata: {str(e)}"
    finally:
        cursor.close()
        db.close()

@app.route('/update_student/<student_id>', methods=['POST'])
def update_student(student_id):
    """Ã–ÄŸrenci isim/numara gÃ¼ncelleme."""
    db = get_db_connection()
    cursor = db.cursor(dictionary=True)
    try:
        data = request.get_json()
        query = "UPDATE student_list SET studentName = %s, studentLastname = %s, studentNo = %s WHERE studentID = %s"
        cursor.execute(query, (data.get('ad'), data.get('soyad'), data.get('numara'), student_id))
        db.commit()
        return jsonify({'success': True, 'message': 'GÃ¼ncelleme baÅŸarÄ±lÄ±'})
    except Exception as e:
        db.rollback()
        return jsonify({'success': False, 'message': str(e)})
    finally:
        cursor.close()
        db.close()

@app.route('/delete_student/<student_id>', methods=['POST'])
def delete_student(student_id):
    """Ã–ÄŸrenci ve TÃœM dosyalarÄ±nÄ± silme."""
    db = get_db_connection()
    cursor = db.cursor(dictionary=True)
    try:
        # Ã–nce dosya bilgisini al
        cursor.execute("SELECT stlFile FROM student_list WHERE studentID = %s", (student_id,))
        record = cursor.fetchone()
        
        # DB'den sil
        cursor.execute("DELETE FROM cavity_scores WHERE studentID = %s", (student_id,))
        cursor.execute("DELETE FROM student_list WHERE studentID = %s", (student_id,))
        db.commit()
        
        # DosyalarÄ± Sil
        if record and record['stlFile']:
            # 1. Orijinal dosya (static/uploads/dis.stl)
            original_full_path = os.path.join('static', record['stlFile'])
            if os.path.exists(original_full_path):
                try: 
                    os.remove(original_full_path)
                except: 
                    pass
            
            # 2. Analiz edilmiÅŸ dosya (static/uploads/analyzed/dis.stl)
            filename = os.path.basename(original_full_path)
            analyzed_full_path = os.path.join(app.config['ANALYZED_FOLDER'], filename)
            
            if os.path.exists(analyzed_full_path):
                try: 
                    os.remove(analyzed_full_path)
                except: 
                    pass

            # 3. Renkli mesh dosyalarÄ±
            colored_filename = filename.replace('.stl', '_colored.ply')
            cavity_filename = filename.replace('.stl', '_cavity.ply')
            colored_full_path = os.path.join(app.config['ANALYZED_FOLDER'], colored_filename)
            cavity_full_path = os.path.join(app.config['ANALYZED_FOLDER'], cavity_filename)
            
            if os.path.exists(colored_full_path):
                try: 
                    os.remove(colored_full_path)
                except: 
                    pass
                    
            if os.path.exists(cavity_full_path):
                try: 
                    os.remove(cavity_full_path)
                except: 
                    pass

        return jsonify({'success': True, 'message': 'Silme baÅŸarÄ±lÄ±'})
    except Exception as e:
        db.rollback()
        return jsonify({'success': False, 'message': str(e)})
    finally:
        cursor.close()
        db.close()

if __name__ == "__main__":
    app.run(debug=True)