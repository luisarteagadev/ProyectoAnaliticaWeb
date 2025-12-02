import numpy as np
import pandas as pd
import ast
import joblib

# # Ejemplo cargando CSV
# df_jobs = pd.read_csv("data/jobs.csv")

# def str_to_array(s):
#     return np.fromstring(s.strip("[]"), sep=' ')
# df_jobs['TF_IDF'] = df_jobs['TF_IDF'].apply(str_to_array)
# job_vectors = np.vstack(df_jobs['TF_IDF'].values)
# job_vectors = job_vectors.astype('float32')
# print(type(job_vectors))
# print(job_vectors.dtype)
# print(job_vectors.shape)


carreras = ['Contabilidad', 'Ingeniería Civil', 'Ingeniería Industrial', 
            'Ingeniería de sistemas', 'Marketing']

# Crear diccionario de mapeo: número -> carrera
career_map = {i: carrera for i, carrera in enumerate(carreras)}
clasificador = joblib.load('models/clasificador_model.pkl')

def predecir_carrera(vector):
    """
    Recibe un vector de características (1D) y devuelve la carrera predicha.
    """
    vector_2d = vector.reshape(1, -1)           # Convertir a 2D
    categoria_num = clasificador.predict(vector_2d)[0]  # Predecir
    return career_map[categoria_num]  


vectors = np.load('data/jobs_vectors.npy')
primer_vector = vectors[0]
pred_career = predecir_carrera(primer_vector)

print("Carrera predicha:", pred_career)