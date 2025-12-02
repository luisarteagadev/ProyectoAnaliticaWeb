import re
import unicodedata
import spacy

class TextPreprocessor:
    def __init__(self, language_model="es_core_news_sm"):
        # Cargar modelo spaCy
        self.nlp = spacy.load(language_model)

    def quitar_tildes(self, texto):
        texto_normalizado = unicodedata.normalize('NFD', texto)
        texto_sin_tildes = ''.join(
            c for c in texto_normalizado if unicodedata.category(c) != 'Mn'
        )
        return texto_sin_tildes

    def clean_text(self, texto, remove_names=True, remove_stopwords=True):
        
        # Convertir a minúsculas
        texto = texto.lower()

        # Quitar correos
        texto = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', ' ', texto)
        # Quitar LinkedIn
        texto = re.sub(r'https?://\S+|www\.\S+|linkedin\.com/\S+', '', texto, flags=re.IGNORECASE)

        # Quitar números de teléfono
        texto = re.sub(
            r'(\+?\d{1,3}[\s\-]?)?(\(?\d{2,3}\)?[\s\-]?)?(\d[\s\-]?){6,10}', 
            ' ', 
            texto
        )

        # Quitar DNI o RUC (8 u 11 dígitos)
        texto = re.sub(r'\b\d{8,11}\b', ' ', texto)

        # Eliminar caracteres especiales (dejando solo letras y espacios)
        texto = re.sub(r'[^a-záéíóúñü ]', ' ', texto)

        # Eliminar nombres detectados por spaCy
        if remove_names:
            doc = self.nlp(texto)
            texto = " ".join([token.text for token in doc if token.ent_type_ != "PER"])

        # Eliminar espacios extra
        texto = re.sub(r'\s+', ' ', texto).strip()

        # Quitar tildes
        texto = self.quitar_tildes(texto)

        #  Eliminar stopwords
        if remove_stopwords:
            doc = self.nlp(texto)
            texto = " ".join([token.text for token in doc if not token.is_stop and len(str(token).strip())>3])

        return texto
