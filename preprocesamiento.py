"""Anonimización, normalización y validación del esquema clínico.
El LLM es una dependencia de este módulo; su implementación está en llm.py.
"""
from __future__ import annotations
import hashlib
import hmac
import json
import os
import re
import unicodedata
from copy import deepcopy
from datetime import datetime
from difflib import SequenceMatcher

DEBUG = os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}


def _sin_tildes(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

def _regex_insensible_tildes(palabra):
    """'Lopez' -> patrón que también acepta 'López', 'LOPEZ', etc."""
    equivalentes = {"a": "aáà", "e": "eéè", "i": "iíì", "o": "oóò", "u": "uúùü", "n": "nñ"}
    partes = []
    for ch in _sin_tildes(palabra.lower()):
        partes.append(f"[{equivalentes[ch]}]" if ch in equivalentes else re.escape(ch))
    return "".join(partes)

PALABRAS_NO_NOMBRE = {
    "de", "del", "la", "las", "los", "y", "san", "santa", "paciente", "senora", "senor",
    "sra", "sr", "dr", "dra", "anos", "ano", "edad", "sexo", "femenino", "masculino",
    "historia", "clinica", "consulta", "medico", "medica", "general", "reumatologia",
    "documento", "cedula", "identificacion", "fecha", "hora", "tipo", "numero",
    "femenina", "femenino", "masculina", "masculino", "mujer", "hombre", "refiere", "presenta",
    "consulta", "control", "ingreso", "motivo", "edad", "sexo", "genero", "ocupacion",
    "telefono", "direccion", "eps", "regimen", "ninguno", "ninguna", "no", "registra",
}

# Vocabulario clínico/anatómico (sin tildes, minúsculas) 
PALABRAS_CLINICAS = {
    "dolor", "dolores", "doloroso", "dolorosa", "rigidez", "rigido", "rigida",
    "inflamacion", "inflamado", "inflamada", "hinchazon", "edema", "calor", "rubor",
    "sinovitis", "artritis", "artralgia", "artralgias", "artrosis", "tendinitis",
    "fiebre", "fatiga", "cansancio", "malestar", "debilidad", "astenia", "adinamia",
    "mano", "manos", "muneca", "munecas", "dedo", "dedos", "codo", "codos", "hombro",
    "hombros", "rodilla", "rodillas", "tobillo", "tobillos", "cadera", "caderas",
    "pie", "pies", "columna", "cuello", "espalda", "brazo", "brazos", "pierna", "piernas",
    "ojo", "ojos", "boca", "piel", "sangre", "orina", "marcha", "carne", "nodulo",
    "nodulos", "deformidad", "deformidades", "presion", "peso", "talla", "pulso",
    "rosado", "rosada", "rosacea", "lupus", "gota", "ulcera", "ulceras", "eritema",
    "cronico", "cronica", "agudo", "aguda", "matutina", "matutino", "manana", "noche",
    "bilateral", "simetrico", "simetrica", "derecha", "derecho", "izquierda", "izquierdo",
}

_TOKEN_NOMBRE = r"[A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑáéíóúñü]+"

_TOKEN_PALABRA = r"[A-Za-zÁÉÍÓÚÑáéíóúñü]+"

class Anonimizador:
    """Anonimización basada en reglas para historias clínicas colombianas.

    Reemplaza: nombres (paciente, acompañante, profesionales), documentos de
    identidad, teléfonos, correos, direcciones, fecha de nacimiento y números
    de historia/ingreso. Conserva: edad, sexo, municipio, ocupación y datos
    clínicos, que son necesarios para el modelo.
    """

    ETIQUETAS_NOMBRE = (
        r"nombres?(?:\s+y\s+apellidos)?|nombre\s+completo|apellidos?|paciente|usuari[oa]|"
        r"acompa[ñn]ante|acudiente|responsable|familiar|contacto\s+de\s+emergencia|"
        r"m[ée]dic[oa](?:\s+tratante)?|profesional(?:\s+de\s+la\s+salud)?|especialista|"
        r"elaborado\s+por|firmado\s+por|atendido\s+por|realizado\s+por|nombre\s+del\s+\w+"
    )

    def __init__(self, nombres_conocidos=None):
        self.nombres = set()
        for n in nombres_conocidos or []:
            self.agregar_nombre(n)

    # ---- nombres ------------------------------------------------------------
    def agregar_nombre(self, nombre):
        if not nombre:
            return
        for tok in re.findall(_TOKEN_PALABRA, str(nombre)):
            if len(tok) >= 3 and _sin_tildes(tok.lower()) not in PALABRAS_NO_NOMBRE:
                self.nombres.add(tok)

    def _detectar_nombres(self, texto):
        # "Nombre: Juan Pérez Edad: 40" -> "Juan Pérez"
        # Etiqueta sin importar mayúsculas, pero el valor debe ir con Mayúscula inicial
        # (evita tomar como nombre texto libre como "Paciente: refiere dolor...").
        patron = re.compile(
            rf"(?m)\b(?i:{self.ETIQUETAS_NOMBRE})\s*[:\-]\s*"
            rf"((?:{_TOKEN_NOMBRE}\.?)(?:[ \t]+{_TOKEN_NOMBRE}\.?){{0,5}})"
        )
        for m in patron.finditer(texto):
            candidato = []
            for tok in m.group(1).split():
                limpio = _sin_tildes(tok.strip(".").lower())
                if limpio in PALABRAS_NO_NOMBRE or limpio in {"cc", "ti", "ce", "id", "no"}:
                    break
                candidato.append(tok.strip("."))
            if candidato:
                self.agregar_nombre(" ".join(candidato))

        # "Dr. Juan Pérez", "DRA. ANA ROSERO"
        for m in re.finditer(
            rf"\b(?:Dra?|DRA?|Doctora?|DOCTORA?)\.?\s+((?:{_TOKEN_NOMBRE})(?:\s+{_TOKEN_NOMBRE}){{0,3}})",
            texto,
        ):
            self.agregar_nombre(m.group(1))

    def _reemplazar_nombres(self, texto):
        # Los más largos primero para no dejar fragmentos
        for tok in sorted(self.nombres, key=len, reverse=True):
            patron = rf"(?<![\w]){_regex_insensible_tildes(tok)}(?![\w])"
            if _sin_tildes(tok.lower()) in PALABRAS_CLINICAS:
                # Nombre que también es palabra clínica ("Dolores"): solo se reemplaza
                # cuando va con mayúscula inicial; "refiere dolores" se conserva.
                texto = re.sub(patron, lambda m: "[NOMBRE]" if m.group()[0].isupper() else m.group(), texto,
                               flags=re.IGNORECASE)
            else:
                texto = re.sub(patron, "[NOMBRE]", texto, flags=re.IGNORECASE)
        # Variantes mal leídas por el OCR ("LEDY" por "LEIDY"): similitud >= 0.8
        claves = {_sin_tildes(n.lower()) for n in self.nombres if len(n) >= 4}

        def _difuso(m):
            # Solo palabras con mayúscula inicial (así aparecen los nombres) y que
            # no sean vocabulario clínico: evita borrar "marcha" por "Marta".
            if not m.group()[0].isupper():
                return m.group()
            tok = _sin_tildes(m.group().lower())
            if tok in PALABRAS_NO_NOMBRE or tok in PALABRAS_CLINICAS:
                return m.group()
            for n in claves:
                if tok[0] == n[0] and abs(len(tok) - len(n)) <= 1 and \
                        SequenceMatcher(None, tok, n).ratio() >= 0.8:
                    return "[NOMBRE]"
            return m.group()
        if claves:
            texto = re.sub(r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñü\[])[A-Za-zÁÉÍÓÚÑáéíóúñü]{4,}(?![A-Za-zÁÉÍÓÚÑáéíóúñü\]])",
                           _difuso, texto)
        texto = re.sub(r"\[NOMBRE\](?:[ \t]+\[NOMBRE\])+", "[NOMBRE]", texto)
        return texto

    # ---- identificadores -------------------------------------------------
    @staticmethod
    def _pista_ruralidad(valor):
        v = _sin_tildes(valor.lower())
        if re.search(r"\b(vereda|corregimiento|finca|resguardo|zona rural|rural|km|kilometro)\b", v):
            return " (zona rural)"
        if re.search(r"\b(barrio|calle|cl|cll|carrera|cra|kr|avenida|av|apto|urbanizacion|conjunto)\b", v):
            return " (zona urbana)"
        return ""

    def anonimizar(self, texto):
        if not texto:
            return texto
        self._detectar_nombres(texto)
        t = texto

        # Correos
        t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", t)

        # Fecha de nacimiento (se conserva la edad, que viene aparte):
        # "Fecha de nacimiento: 12/03/1985", "F. Nac 1985-03-12", "Nacido el 12 de marzo de 1985"
        t = re.sub(
            r"(?i)\b(fecha\s+(?:de\s+)?nacimiento|f\.?\s*(?:de\s*)?nac(?:imiento)?\.?|"
            r"nacid[oa](?:\s+el)?|naci[óo](?:\s+el)?)"
            r"\s*[:\-]?\s*"
            r"(?:\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}|"
            r"\d{1,2}\s+(?:de\s+)?[a-záéíóú]+\.?\s+(?:de\s+|del\s+)?\d{2,4})",
            "[FECHA_NAC]", t,
        )

        # Documentos de identidad con etiqueta
        t = re.sub(
            r"(?i)\b(c\.?\s?c\.?|t\.?\s?i\.?|c\.?\s?e\.?|r\.?\s?c\.?|pasaporte|"
            r"c[ée]dula(?:\s+de\s+ciudadan[íi]a)?|documento(?:\s+de\s+identidad)?|"
            r"identificaci[óo]n|n[úu]mero\s+de\s+documento|no\.?\s+documento)"
            r"(\s*(?:n[°ºo.]*)?\s*[:#\-]?\s*)(?:[A-Z]{1,2}\s*)?\d[\d.\s]{4,14}\d",
            r"\1\2[DOCUMENTO]", t,
        )
        # Cédulas sueltas con puntos de miles: 1.085.234.567 / 30.456.789
        t = re.sub(r"(?<![\d.,])\d{1,3}(?:\.\d{3}){2,3}(?![\d.,])", "[DOCUMENTO]", t)

        # Historia clínica / ingreso / admisión
        t = re.sub(
            r"(?i)\b(historia\s+cl[íi]nica|h\.\s?c\.|hc|n[°º]?\s*de\s*historia|ingreso|admisi[óo]n|"
            r"n[°º]\s*atenci[óo]n|consecutivo|factura|autorizaci[óo]n)"
            r"(\s*(?:n[°ºo.]*)?\s*[:#\-]?\s*)(?!\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4})([A-Z]{0,4}-?\d[\w\-]{3,})",
            r"\1\2[ID_ATENCION]", t,
        )

        # Teléfonos con etiqueta y celulares colombianos sueltos
        t = re.sub(
            r"(?i)\b(tel[ée]fonos?|tel\.?|celular|cel\.?|m[óo]vil|whatsapp|contacto)"
            r"(\s*[:#\-]?\s*)(?:\+?57\s*)?\(?\d[\d\s\-()]{5,}\d",
            r"\1\2[TELEFONO]", t,
        )
        t = re.sub(r"(?<!\d)(?:\+?57[\s\-]?)?3\d{2}[\s\-]?\d{3}[\s\-]?\d{4}(?!\d)", "[TELEFONO]", t)

        # Números largos sueltos (7+ dígitos): cédulas sin puntos, registros, códigos
        # de paciente. Ningún valor de laboratorio habitual tiene 7 dígitos seguidos.
        t = re.sub(r"(?<![\d.,])\d{7,12}(?![\d.,])", "[ID_NUM]", t)

        # Dirección con etiqueta (se conserva una pista de ruralidad)
        def _dir(m):
            return f"{m.group(1)}: [DIRECCION]{self._pista_ruralidad(m.group(2))}"
        t = re.sub(r"(?im)\b(direcci[óo]n|domicilio)\s*[:\-]\s*([^\n]+)", _dir, t)

        # Direcciones sueltas: "Cra 25 # 14-30", "Calle 18 No. 32A-15"
        t = re.sub(
            r"(?i)\b(?:calle|cll?|carrera|cra|kra?|cr|avenida|av|transversal|tv|diagonal|dg)\.?\s*"
            r"\d+\s*[a-z]?\s*(?:bis)?\s*(?:#|n[°ºo.]|no\.?)\s*\d+\s*[a-z]?\s*[-–]\s*\d+",
            "[DIRECCION]", t,
        )

        # Nombres detectados (en todo el documento)
        t = self._reemplazar_nombres(t)
        return t

_CLAVES_NOMBRE = re.compile(
    r"(^|_)(nombres?|apellidos?|nombre_completo|paciente_nombre|acudiente|acompanante|"
    r"responsable|medico|profesional|firma|especialista)($|_)"
)

_CLAVES_SENSIBLES = re.compile(
    r"(^|_)(cedula|cc|documento|num_doc|numero_documento|identificacion|dni|pasaporte|"
    r"telefono|tel|celular|movil|whatsapp|email|correo|mail|direccion|domicilio|"
    r"historia_clinica|hc|nhc|num_historia|ingreso|admision|fecha_nacimiento|fecha_nac|"
    r"f_nac|fnac|nacimiento|birth_date|birthdate|dob)($|_)"
)

_CLAVES_NO_SENSIBLES = re.compile(r"farmaco|medicamento|droga|examen|estudio|laboratorio|diagnostico")

def _clave_normalizada(k):
    k = re.sub(r"([a-z])([A-Z])", r"\1_\2", _sin_tildes(str(k)))  # camelCase -> camel_Case
    return re.sub(r"[^a-z0-9]+", "_", k.lower()).strip("_")

def anonimizar_json(obj, anon, hallazgos):
    """Elimina llaves identificables (guardando sus valores para buscarlos en
    texto libre) y anonimiza todos los valores de texto."""
    if isinstance(obj, dict):
        limpio = {}
        for k, v in obj.items():
            kn = _clave_normalizada(k)
            if not _CLAVES_NO_SENSIBLES.search(kn):
                if _CLAVES_NOMBRE.search(kn) and isinstance(v, (str, list)):
                    for n in (v if isinstance(v, list) else [v]):
                        anon.agregar_nombre(n)
                    continue
                if _CLAVES_SENSIBLES.search(kn):
                    if kn in {"cedula", "cc", "documento", "numero_documento", "identificacion", "num_doc"}:
                        hallazgos["documento"] = str(v)
                    continue
            limpio[k] = anonimizar_json(v, anon, hallazgos)
        return limpio
    if isinstance(obj, list):
        return [anonimizar_json(v, anon, hallazgos) for v in obj]
    if isinstance(obj, str):
        return obj  # se anonimiza en una segunda pasada, cuando ya se conocen todos los nombres
    return obj

def anonimizar_strings(obj, anon):
    if isinstance(obj, dict):
        return {k: anonimizar_strings(v, anon) for k, v in obj.items()}
    if isinstance(obj, list):
        return [anonimizar_strings(v, anon) for v in obj]
    if isinstance(obj, str):
        return anon.anonimizar(obj)
    return obj

def generar_id(semilla):
    """Crea un ID seudónimo; no conserva el identificador del archivo de origen."""
    salt = os.getenv("ANON_SALT", "").strip()
    if not salt or salt.upper().startswith("CAMBIA_ESTO"):
        # Sin secreto, el ID se puede revertir probando todas las cédulas posibles.
        raise RuntimeError(
            "ANON_SALT no está definido (o conserva el valor de ejemplo). "
            "Configure un secreto largo y aleatorio en .env, p. ej. con: openssl rand -hex 32"
        )
    digest = hmac.new(salt.encode(), str(semilla).encode(), hashlib.sha256).hexdigest()
    # 12 caracteres hex = 48 bits (~2,8 × 10^14 valores): con 100.000 pacientes la
    # probabilidad de que dos compartan ID es ~0,002 %. Antes eran 10^6 valores (~40 % con 1.000).
    return f"S{digest[:12].upper()}"


def normalizar_etiqueta(valor):
    """Normaliza la etiqueta de referencia; no la predice ni la envía al LLM."""
    if valor is None:
        return None
    etiqueta = _sin_tildes(str(valor)).strip().upper()
    etiqueta = re.sub(r"[\s_-]+", " ", etiqueta)
    return etiqueta if etiqueta in {"AR", "NO AR"} else None


PLANTILLA = {
    "id": None,
    "demografia": {"edad": None, "sexo": None, "ocupacion": None, "ruralidad": None, "municipio": None},
    "motivo": None,
    "evolucion": {"duracion_semanas": None, "inicio": None, "curso": None,
                  "rigidez_matutina_min": None, "rigidez_despues_del_reposo": None,
                  "observaciones": None},
    "articulaciones": [],
    "sintomas": {
        **{
            nombre: {"presente": None, "temporalidad": None, "observaciones": None}
            for nombre in ("fiebre", "ojo_rojo", "diarrea", "fatiga")
        },
        "otros": [],
        "observaciones": None
    },
    "antecedentes": {
        "enfermedades": [], "familiares": [], "gineco": None,
        "toxicos": {
            "tabaco": {"actual": None, "exfumador": None, "sin_tabaco_desde_anios": None,
                       "tiempo_fumando_anios": None, "observaciones": None},
            "alcohol": {"actual": None, "frecuencia": None, "observaciones": None},
            "otras_sustancias": [],
        },
        "alergias": [], "cirugias": [], "exposiciones": [], "observaciones": None,
    },
    "medicacion": [],
    "signos": {"pa_sis": None, "pa_dia": None, "fc": None, "peso_kg": None,
               "talla_cm": None, "observaciones": None},
    "laboratorio": [],
    "texto_normalizado": None,
    "texto_original": None,
}

PLANTILLA_ITEMS = {
    "articulaciones": {"sitio": None, "dedo": None, "lado": None, "dolor": None,
                       "dolor_temporalidad": None, "hinchazon_referida": None,
                       "sinovitis_objetiva": None, "limitacion_movimiento": None,
                       "observaciones": None},
    "sintomas.otros": {"sintoma": None, "presente": None, "temporalidad": None,
                       "observaciones": None},
    "laboratorio": {"prueba": None, "nombre_original": None, "valor": None,
                    "unidades": None, "fecha": None, "observaciones": None},
    "antecedentes.enfermedades": {"nombre": None, "estado": None, "observaciones": None},
    "antecedentes.familiares": {"parentesco": None, "enfermedad": None, "observaciones": None},
    "antecedentes.toxicos.otras_sustancias": {"nombre": None, "actual": None, "observaciones": None},
    "antecedentes.alergias": {"sustancia": None, "reaccion": None, "observaciones": None},
    "antecedentes.cirugias": {"procedimiento": None, "hace_anios": None, "observaciones": None},
    "antecedentes.exposiciones": {"agente": None, "duracion_anios": None,
                                  "temporalidad": None, "observaciones": None},
    "medicacion": {"farmaco": None, "via": None, "dosis_mg": None, "frecuencia": None,
                   "estado": None, "observaciones": None},
}

CAMPOS_NUMERICOS = {
    "demografia.edad", "evolucion.duracion_semanas", "evolucion.rigidez_matutina_min",
    "articulaciones.dedo", "antecedentes.toxicos.tabaco.sin_tabaco_desde_anios",
    "antecedentes.toxicos.tabaco.tiempo_fumando_anios", "antecedentes.cirugias.hace_anios",
    "antecedentes.exposiciones.duracion_anios",
    "signos.pa_sis", "signos.pa_dia", "signos.fc", "signos.peso_kg", "signos.talla_cm",
    "laboratorio.valor",
    "medicacion.dosis_mg",
}

CAMPOS_BOOL = {
    "antecedentes.toxicos.tabaco.actual", "antecedentes.toxicos.tabaco.exfumador",
    "antecedentes.toxicos.alcohol.actual", "evolucion.rigidez_despues_del_reposo",
}

PRUEBAS_LAB = {
    "vsg_mm_h": "vsg_mm_h", "vsg": "vsg_mm_h", "esr": "vsg_mm_h", "eritrosedimentacion": "vsg_mm_h",
    "pcr": "pcr", "crp": "pcr", "proteina c reactiva": "pcr",
    "fr": "fr", "factor reumatoide": "fr", "ra test": "fr",
    "anti_ccp_u_ml": "anti_ccp_u_ml", "anti_ccp": "anti_ccp_u_ml", "anti ccp": "anti_ccp_u_ml",
    "anti-ccp": "anti_ccp_u_ml", "acpa": "anti_ccp_u_ml",
    "hemoglobina_g_dl": "hemoglobina_g_dl", "hemoglobina": "hemoglobina_g_dl",
    "hb": "hemoglobina_g_dl", "hb_g_dl": "hemoglobina_g_dl", "hgb": "hemoglobina_g_dl",
    "creatinina_mg_dl": "creatinina_mg_dl", "creatinina": "creatinina_mg_dl",
    "tfg": "tfg", "tasa de filtracion glomerular": "tfg",
    "otra": "otra",
}

def _a_numero(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v) if float(v).is_integer() else round(float(v), 3)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(v))
    if not m:
        return None
    n = float(m.group().replace(",", "."))
    return int(n) if n.is_integer() else round(n, 3)


def _a_dosis_mg(v):
    """Normaliza una dosis textual a mg, incluidas cantidades en g o mcg."""
    if v is None or isinstance(v, bool):
        return None
    m = re.search(r"(-?\d+(?:[.,]\d+)?)\s*(mcg|µg|μg|mg|g)?\b", str(v), re.I)
    if not m:
        return _a_numero(v)
    cantidad = float(m.group(1).replace(",", "."))
    unidad = (m.group(2) or "mg").lower()
    if unidad == "g":
        cantidad *= 1000
    elif unidad in {"mcg", "µg", "μg"}:
        cantidad /= 1000
    return int(cantidad) if cantidad.is_integer() else round(cantidad, 3)

_NUMERO_PURO = re.compile(r"\s*-?\d+(?:[.,]\d+)?\s*")


def _a_valor_lab(v):
    """Número si el valor es un número puro ("6,7" -> 6.7); si no ("positivo 1:80",
    "<5", "negativo"), conserva el texto para no perder el título ni el resultado."""
    if v is None or isinstance(v, (bool, int, float)):
        return _a_numero(v)
    s = re.sub(r"\s+", " ", str(v)).strip()
    if not s or _sin_tildes(s.lower()) in {"null", "none", "n/a", "na", "sin dato", "no reporta"}:
        return None
    return _a_numero(s) if _NUMERO_PURO.fullmatch(s) else s


def _a_bool(v):
    if v is None or isinstance(v, bool):
        return v
    s = _sin_tildes(str(v)).strip().lower()
    if s in {"si", "true", "1", "positivo", "presente", "refiere", "yes", "s"}:
        return True
    if s in {"no", "false", "0", "negativo", "ausente", "niega", "n"}:
        return False
    return None


_CORRECCIONES_ORTOGRAFICAS = {
    "acetaminofen": "acetaminofén", "analisis": "análisis", "asintomatico": "asintomático",
    "asintomaticos": "asintomáticos", "caracteristicas": "características", "clinica": "clínica",
    "cronicas": "crónicas", "dejo": "dejó", "derrame rapido": "derrame rápido",
    "distribucion": "distribución", "ecografia": "ecografía", "episodico": "episódico",
    "esporadico": "esporádico", "exposicion": "exposición", "fisico": "físico",
    "fluctua": "fluctúa", "hb": "Hb", "hinchazon": "hinchazón", "ibague": "Ibagué",
    "impresion": "impresión", "inicio subito": "inicio súbito", "limitacion": "limitación",
    "maximo": "máximo", "maxima": "máxima", "nega": "niega", "perdida": "pérdida",
    "quirurgico": "quirúrgico", "quirurgicos": "quirúrgicos", "radiografia": "radiografía",
    "radiografias": "radiografías", "rapido": "rápido", "reumatologia": "reumatología",
    "reumatologicos": "reumatológicos", "revision": "revisión", "serologia": "serología",
    "sintomatico": "sintomático", "subito": "súbito", "traidos": "traídos",
    "valoracion": "valoración",
}


def _corregir_ortografia(texto):
    for incorrecta, correcta in _CORRECCIONES_ORTOGRAFICAS.items():
        patron = re.compile(rf"(?<!\w){re.escape(incorrecta)}(?!\w)", re.IGNORECASE)

        def reemplazar(match):
            original = match.group()
            if original.isupper():
                return correcta.upper()
            if original[:1].isupper():
                return correcta.capitalize()
            return correcta

        texto = patron.sub(reemplazar, texto)
    return texto


def _es_negacion_antecedente(texto):
    if not isinstance(texto, str):
        return False
    texto = _sin_tildes(texto).strip().lower()
    return bool(re.match(
        r"^(?:no conoce|no refiere|no presenta|no tiene|niega|nega|sin antecedentes|"
        r"sin alergias|sin historia|ausencia de|no hay antecedentes)\b",
        texto,
    ))

def _normalizar_valor(ruta, v):
    if ruta in {"medicacion.dosis_mg", "plan.medicamentos.dosis_mg",
                "plan.medicamentos.dosis_maxima_diaria_mg"}:
        return _a_dosis_mg(v)
    if ruta == "laboratorio.valor":
        return _a_valor_lab(v)
    if ruta in CAMPOS_NUMERICOS:
        return _a_numero(v)
    if ruta in CAMPOS_BOOL or ruta.endswith((".presente", ".dolor", ".hinchazon_referida", ".sinovitis_objetiva", ".actual", ".exfumador")):
        return _a_bool(v)
    if ruta == "laboratorio.prueba" and v is not None:
        s = re.sub(r"\s+", " ", _sin_tildes(str(v)).strip().lower())
        return PRUEBAS_LAB.get(s, "otra")
    if ruta == "demografia.sexo" and v is not None:
        s = _sin_tildes(str(v)).strip().lower()
        return "F" if s.startswith(("f", "mujer")) else "M" if s.startswith(("m", "hombre", "varon")) else None
    if ruta == "articulaciones.lado" and v is not None:
        s = _sin_tildes(str(v)).strip().lower()
        return ("izq" if s.startswith("izq") else "der" if s.startswith("der")
                else "bilateral" if s.startswith(("bil", "ambos", "ambas")) else None)
    if ruta in {
        "demografia.ruralidad", "evolucion.inicio", "evolucion.curso",
        "articulaciones.dolor_temporalidad", "sintomas.fiebre.temporalidad",
        "sintomas.ojo_rojo.temporalidad", "sintomas.diarrea.temporalidad",
        "sintomas.fatiga.temporalidad", "antecedentes.enfermedades.estado",
        "antecedentes.exposiciones.temporalidad", "medicacion.estado",
        "medicacion.via",
    } and v is not None:
        s = _sin_tildes(str(v)).strip().lower()
        opciones = {
            "demografia.ruralidad": {"rural": "rural", "urbano": "urbano", "urbana": "urbano"},
            "evolucion.inicio": {
                "agudo": "agudo", "subagudo": "subagudo", "insidioso": "insidioso",
                "insidiosa": "insidioso",
            },
            "evolucion.curso": {
                "episodico": "episodico", "episodica": "episodico", "intermitente": "intermitente",
                "persistente": "persistente", "progresivo": "progresivo", "progresiva": "progresivo",
            },
            "articulaciones.dolor_temporalidad": {
                "actual": "actual", "episodico": "episodica", "episodica": "episodica",
                "intermitente": "episodica", "previo": "previa", "previa": "previa",
            },
            **{
                f"sintomas.{nombre}.temporalidad": {
                    "actual": "actual", "episodico": "episodica", "episodica": "episodica",
                    "intermitente": "episodica", "previo": "previa", "previa": "previa",
                }
                for nombre in ("fiebre", "ojo_rojo", "diarrea", "fatiga")
            },
            "antecedentes.enfermedades.estado": {
                "activa": "activa", "actual": "activa", "previa": "previa",
                "resuelta": "resuelta", "resuelto": "resuelta",
            },
            "antecedentes.exposiciones.temporalidad": {
                "actual": "actual", "previo": "previa", "previa": "previa",
                "episodico": "episodica", "episodica": "episodica",
            },
            "medicacion.estado": {
                "actual": "actual", "vigente": "actual", "previo": "previa",
                "previa": "previa", "suspendido": "suspendida", "suspendida": "suspendida",
            },
            "medicacion.via": {
                "oral": "oral", "via oral": "oral", "por via oral": "oral",
                "topica": "topica", "via topica": "topica", "por via topica": "topica",
                "subcutanea": "subcutanea", "via subcutanea": "subcutanea",
                "intramuscular": "intramuscular", "via intramuscular": "intramuscular",
                "intravenosa": "intravenosa", "via intravenosa": "intravenosa",
            },
        }
        return opciones[ruta].get(s)
    if isinstance(v, str):
        v = _corregir_ortografia(re.sub(r"\s+", " ", v).strip())
        if v == "" or _sin_tildes(v.lower()) in {"null", "none", "no reporta", "n/a", "na", "sin dato", "desconocido"}:
            return None
        if "[" in v and re.fullmatch(r"(\[[A-Z_]+\]\s*)+", v):
            return None
    return v

def ajustar_a_esquema(data, plantilla=None, ruta=""):
    """Garantiza todas las llaves del esquema, tipos correctos y descarta llaves
    desconocidas (excepto en 'laboratorio', donde se aceptan exámenes extra)."""
    plantilla = PLANTILLA if plantilla is None else plantilla
    data = data if isinstance(data, dict) else {}
    salida = {}
    for clave, defecto in plantilla.items():
        r = f"{ruta}.{clave}" if ruta else clave
        valor = data.get(clave, deepcopy(defecto))
        if isinstance(defecto, dict):
            # Admite respuestas de modelos que todavía usan el esquema anterior.
            if isinstance(valor, (bool, str)) and r.startswith("sintomas."):
                valor = {"presente": _a_bool(valor)}
            elif isinstance(valor, (bool, str)) and r in {
                "antecedentes.toxicos.tabaco", "antecedentes.toxicos.alcohol",
            }:
                actual = _a_bool(valor)
                if r.endswith("alcohol") and actual is None:
                    valor = {"actual": True, "frecuencia": str(valor)}
                else:
                    valor = {"actual": actual}
            salida[clave] = ajustar_a_esquema(valor, defecto, r)
        elif isinstance(defecto, list):
            valor = valor if isinstance(valor, list) else ([] if valor is None else [valor])
            sub = PLANTILLA_ITEMS.get(r)
            if sub:
                adaptados = []
                for item in valor:
                    if isinstance(item, dict):
                        item = dict(item)
                        if r == "articulaciones" and "sinovitis" in item:
                            item.setdefault("sinovitis_objetiva", item.pop("sinovitis"))
                        adaptados.append(item)
                    elif isinstance(item, str):
                        claves_texto = {
                            "antecedentes.enfermedades": "nombre",
                            "antecedentes.familiares": "enfermedad",
                            "antecedentes.toxicos.otras_sustancias": "nombre",
                            "antecedentes.alergias": "sustancia",
                            "antecedentes.cirugias": "procedimiento",
                            "antecedentes.exposiciones": "agente",
                        }
                        campo = claves_texto.get(r)
                        if campo:
                            item = {campo: item}
                            if r == "antecedentes.familiares" and ":" in item[campo]:
                                parentesco, enfermedad = item[campo].split(":", 1)
                                item.update(parentesco=parentesco.strip(), enfermedad=enfermedad.strip())
                            adaptados.append(item)
                items = [ajustar_a_esquema(it, sub, r) for it in adaptados]
                if r == "articulaciones":
                    for item in items:
                        sitio = item.get("sitio")
                        if isinstance(sitio, str):
                            m = re.fullmatch(r"\s*(MCF|IFP|IFD|MTF)\s*([1-5])\s*", sitio, re.I)
                            if m:
                                item["sitio"] = m.group(1).upper()
                                if item["dedo"] is None:
                                    item["dedo"] = int(m.group(2))
                            elif re.fullmatch(r"\s*(MCF|IFP|IFD|MTF)\s*[1-5]\s*(?:\.\.|a|al|-)\s*(?:MCF|IFP|IFD|MTF)?\s*[1-5]\s*", sitio, re.I):
                                m = re.search(r"MCF|IFP|IFD|MTF", sitio, re.I)
                                item["sitio"] = m.group(0).upper()
                                item["dedo"] = None
                salida[clave] = [it for it in items if any(x is not None for x in it.values())]
            else:
                salida[clave] = [x for x in (_normalizar_valor(r, x) for x in valor) if x not in (None, "")]
        else:
            salida[clave] = _normalizar_valor(r, valor)
    if ruta == "antecedentes":
        negaciones = []
        for clave, campos_texto in {
            "enfermedades": ("nombre", "observaciones"),
            "familiares": ("enfermedad", "observaciones"),
            "alergias": ("sustancia", "reaccion", "observaciones"),
            "cirugias": ("procedimiento", "observaciones"),
            "exposiciones": ("agente", "observaciones"),
        }.items():
            positivos = []
            for item in salida[clave]:
                principal = item.get(campos_texto[0])
                if principal and not _es_negacion_antecedente(principal):
                    principal = None
                if principal is None and not item.get(campos_texto[0]):
                    principal = next(
                        (item.get(campo) for campo in campos_texto[1:]
                         if _es_negacion_antecedente(item.get(campo))),
                        None,
                    )
                if principal:
                    negaciones.append(principal)
                else:
                    positivos.append(item)
            salida[clave] = positivos
        if negaciones:
            nota = salida["observaciones"] or ""
            for negacion in negaciones:
                if negacion not in nota:
                    nota = f"{nota.rstrip()} {negacion}".strip()
            salida["observaciones"] = nota or None
    elif ruta == "sintomas":
        positivos, negaciones = [], []
        for item in salida["otros"]: 
            if item.get("presente") is False:
                negaciones.append(item.get("observaciones") or f"Niega {item.get('sintoma')}")
            else:
                positivos.append(item)
        salida["otros"] = positivos
        if negaciones:
            salida["observaciones"] = " ".join(filter(None, [salida["observaciones"], *negaciones]))
    elif ruta == "":
        contexto = " ".join(
            [salida["evolucion"].get("observaciones") or ""]
            + [item.get("observaciones") or "" for item in salida["articulaciones"]]
        )
        contexto = _sin_tildes(contexto.lower())
        if salida["evolucion"].get("curso") == "episodico" and re.search(
            r"fuera de crisis|intervalos asintomaticos|entre (?:los )?episodios", contexto
        ):
            for articulacion in salida["articulaciones"]:
                if articulacion.get("dolor") is True and articulacion.get("dolor_temporalidad") == "actual":
                    articulacion["dolor_temporalidad"] = "episodica"
    return salida

class PreprocesadorClinico:
    """Prepara cada registro, invoca al extractor LLM y valida su salida."""
    def __init__(self, extractor_llm=None):
        self.extractor_llm = extractor_llm

    def preparar(self, registro):
        fuente = registro["fuente"]
        contenido = registro["contenido"]
        hallazgos = {}
        anon = Anonimizador()

        if fuente == "pdf":
            etiqueta = None
            texto_original = anon.anonimizar(str(contenido or ""))
            contenido_llm = texto_original
            semilla = hashlib.sha256(str(contenido).encode("utf-8")).hexdigest()
            if DEBUG:
                print("============== DEBUG PREPROCESAMIENTO ==============")
                print("DEBUG texto_original:", texto_original)
                print("DEBUG contenido_llm:", contenido_llm)
                print("DEBUG semilla:", semilla)
        elif fuente == "json":
            entrada_llm = deepcopy(contenido)
            etiqueta = None
            if isinstance(entrada_llm, dict):
                etiqueta = normalizar_etiqueta(entrada_llm.get("etiqueta"))
                # Son campos de supervisión: no deben filtrarse al prompt.
                for clave in list(entrada_llm):
                    # "_meta"/"meta": metadatos de generación de los casos sintéticos
                    # (sospecha_medico, patron...), que pueden delatar el diagnóstico.
                    if _clave_normalizada(clave) in {
                        "etiqueta", "label", "clase", "diagnostico_especifico", "analisis",
                        "meta",
                    }:
                        entrada_llm.pop(clave)
            limpio = anonimizar_json(entrada_llm, anon, hallazgos)
            limpio = anonimizar_strings(limpio, anon)
            if isinstance(limpio, dict):
                limpio.pop("id", None)
                limpio.pop("texto_original", None)

            contenido_llm = json.dumps(limpio, ensure_ascii=False, indent=2)
            # texto_original = sección "hallazgos" YA anonimizada; si no existe,
            # se usa el JSON anonimizado completo.
            texto_original = limpio.get("hallazgos") if isinstance(limpio, dict) else None
            if not isinstance(texto_original, str) or not texto_original.strip():
                texto_original = json.dumps(limpio, ensure_ascii=False)

            # Semilla del ID: el documento (mismo paciente -> mismo ID) o, si no hay,
            # el registro completo. No se usan los nombres: dos pacientes pueden
            # llamarse igual y una llave mal detectada daba el mismo ID a muchos.
            semilla = (
                hallazgos.get("documento")
                or json.dumps(contenido, sort_keys=True, ensure_ascii=False)
            )
        else:
            raise ValueError(f"Fuente no soportada: {fuente}")

        return {
            "id": generar_id(semilla),
            "contenido_llm": contenido_llm,
            "texto_original": texto_original,
            "etiqueta": etiqueta,
            "meta": {
                "fuente": fuente,
                "metodo_extraccion": registro.get("metodo_extraccion", fuente),
                "registro": registro.get("registro", 0),
            },
            "hallazgos": hallazgos,
            # Nombres detectados al anonimizar la entrada; solo se usan en memoria
            # para volver a anonimizar la respuesta del LLM (no se guardan).
            "nombres_detectados": sorted(anon.nombres),
        }

    def estructurar(self, registro):
        if self.extractor_llm is None:
            raise RuntimeError("No se configuró un extractor LLM.")
        data = self.extractor_llm.extraer(
            registro["contenido_llm"], registro["meta"]["fuente"]
        )
        if data is None:
            return None

        salida = ajustar_a_esquema(data)
        salida = anonimizar_strings(
            salida, Anonimizador(registro.get("nombres_detectados"))
        )

        salida["id"] = registro["id"]
        salida["texto_original"] = registro["texto_original"]
        salida["_meta"] = {
            **registro["meta"],
            "modelo_llm": getattr(self.extractor_llm.provider, "model", None),
            "fecha_proceso": datetime.now().isoformat(timespec="seconds"),
        }
        # La etiqueta de referencia proviene del archivo fuente, nunca de la respuesta LLM.
        salida["etiqueta"] = registro.get("etiqueta")
        return salida
