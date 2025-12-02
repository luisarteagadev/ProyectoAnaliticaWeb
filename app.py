from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import os
import pandas as pd
import numpy as np
from gensim.models import Word2Vec
import string
import json
from processor_text import TextPreprocessor
import os
import shutil
import numpy as np
import joblib
import pandas as pd
import fitz 
import faiss

# Configuración inicial
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

carreras = ['Contabilidad', 'Ingeniería Civil', 'Ingeniería Industrial', 
            'Ingeniería de sistemas', 'Marketing']

# Crear diccionario de mapeo: número -> carrera
career_map = {i: carrera for i, carrera in enumerate(carreras)}

# Crear carpeta de subidas si no existe
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

preprocessor = TextPreprocessor()
vectorizer = joblib.load('models/vectorizador_tfidf.pkl')
clasificador = joblib.load('models/clasificador_model.pkl')

def predecir_carrera(vector):
    """
    Recibe un vector de características (1D) y devuelve la carrera predicha.
    """
    vector_2d = vector.reshape(1, -1)           # Convertir a 2D
    categoria_num = clasificador.predict(vector_2d)[0]  # Predecir
    return career_map[categoria_num]  



def clean_text_cv(path_cv, preprocessor):
    """
    Extrae y limpia el texto de un CV en PDF.

    Parámetros:
    - path_cv: str, ruta del archivo PDF
    - preprocessor: objeto TextPreprocessor ya inicializado

    Retorna:
    - texto limpio como string
    """
    # Abrir PDF
    doc = fitz.open(path_cv)
    texto_completo = ""

    # Extraer texto página por página
    for page in doc:
        texto_completo += page.get_text() + " "

    doc.close()

    # Limpiar el texto usando TextPreprocessor
    texto_limpio = preprocessor.clean_text(texto_completo)

    return texto_limpio


def get_top_similar_jobs_from_vector(cv_vector, top_n=10,
                                     job_vectors_path="data/jobs_vectors.npy",
                                     metadata_path="data/jobs.csv"):
    """
    Devuelve los top N jobs más similares a un vector de CV usando FAISS (Inner Product)
    como una lista de diccionarios.

    Parámetros:
    - cv_vector: numpy array, vector del CV (1D float32)
    - top_n: int, cantidad de jobs a devolver
    - job_vectors_path: ruta al .npy con vectores de jobs
    - metadata_path: ruta al CSV con career y job_link

    Retorna:
    - lista de diccionarios: [{'job_title': ..., 'company_name': ..., 'job_link': ..., 'similarity': ...}, ...]
    """
    # Asegurarse que el vector es 2D y float32
    query_vector = np.array(cv_vector, dtype='float32').reshape(1, -1)

    # Cargar vectores de jobs y metadatos
    job_vectors = np.load(job_vectors_path).astype('float32')
    job_metadata = pd.read_csv(metadata_path)

    # Normalizar vectores para similitud coseno (Inner Product)
    faiss.normalize_L2(query_vector)
    faiss.normalize_L2(job_vectors)

    # Crear índice FAISS
    d = job_vectors.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(job_vectors)

    # Buscar top N
    similarities, indices = index.search(query_vector, top_n)

    # Construir lista de resultados
    results = []
    for idx, sim in zip(indices[0], similarities[0]):
        job = {
            'job_title': job_metadata.iloc[idx]['job_title'],
            'company_name': job_metadata.iloc[idx]['company_name'],
            'job_link': job_metadata.iloc[idx]['job_link'],
            'similarity':  round(float(sim) * 100, 2)    # convertir a float normal
        }
        results.append(job)

    return results

# Ruta principal
@app.route('/')
def index():
    return render_template('index.html')

# Ruta para subir archivos
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No se ha subido ningún archivo'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No se ha seleccionado ningún archivo'}), 400
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        clean_text=clean_text_cv(filepath,preprocessor)
        cv_vector = vectorizer.transform([clean_text]).toarray().astype('float32')
        resultados = get_top_similar_jobs_from_vector(cv_vector, top_n=10)
        nombre_carrera = predecir_carrera(cv_vector)
        resultados_ordenados = sorted(resultados, key=lambda x: x['similarity'], reverse=True)[:10]
        
        return jsonify({
            'mensaje': 'CV procesado exitosamente',
            'resultados': resultados_ordenados,
            'info':{'carrer':nombre_carrera}
        })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
