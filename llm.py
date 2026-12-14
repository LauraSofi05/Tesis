"""Proveedores LLM y extracción semántica de información clínica."""
from __future__ import annotations
import json
import os
import re

import requests

DEBUG = os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}


class OllamaProvider:
    def __init__(self, host=None, model=None):
        self.host = host or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/api/chat")
        # Migrate the previously documented endpoint; Qwen thinking output is
        # separated from the answer by /api/chat, unlike /api/generate.
        if self.host.rstrip("/").endswith("/api/generate"):
            self.host = self.host.rstrip("/")[:-len("generate")] + "chat"
        self.model = model or os.getenv("LLM_MODEL") or "llama3:8b"
        think = os.getenv("OLLAMA_THINK", "false").strip().lower()
        if think in {"false", "0", "no", "off"}:
            self.think = False
        elif think in {"true", "1", "yes", "on"}:
            self.think = True
        elif think in {"low", "medium", "high", "max"}:
            self.think = think
        else:
            raise ValueError("OLLAMA_THINK debe ser false, true, low, medium, high o max.")

    def send(self, system, user):
        print(f"Enviando a Ollama ({self.model})...")
        try:
            r = requests.post(
                self.host,
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "format": "json",
                    "think": self.think,
                    "options": {"num_predict": 4000, "num_ctx": 8192, "temperature": 0.0, "top_p": 0.8},
                },
                timeout=None,
            )
            if r.status_code == 200:
                cuerpo = r.json()
                mensaje = cuerpo.get("message") or {}
                respuesta = mensaje.get("content")
                if not respuesta and mensaje.get("thinking"):
                    print("Ollama solo devolvió razonamiento; no generó contenido de respuesta.")
                return respuesta
            print(f"Error HTTP {r.status_code}: {r.text[:300]}")
        except requests.exceptions.ConnectionError:
            print(f"No se puede conectar a Ollama en {self.host}")
        except Exception as e:
            print(f"Error: {e}")
        return None

class NvidiaProvider:
    def __init__(self, api_key=None, base_url=None, model=None):
        from openai import OpenAI

        self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
        if not self.api_key:
            raise RuntimeError("Falta NVIDIA_API_KEY en el .env")
        self.base_url = (base_url or os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")).strip()
        self.model = (model or os.getenv("LLM_MODEL") or "meta/llama-3.1-70b-instruct").strip()
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def send(self, system, user):
        print(f"Enviando a NVIDIA NIM ({self.model})...")
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=4000,
        )
        try:
            try:
                resp = self.client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
            except Exception:
                resp = self.client.chat.completions.create(**kwargs)  # modelo sin modo JSON
            return resp.choices[0].message.content
        except Exception as e:
            print(f"Error: {e}")
            return None


class GeminiProvider:
    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Falta GEMINI_API_KEY en el .env")
        self.model = (model or os.getenv("LLM_MODEL") or "gemini-1.5-flash-latest").strip()
        self.base_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"

    def send(self, system, user):
        print(f"Enviando a Gemini ({self.model})...")
        try:
            # Gemini usa 'systemInstruction' para el system prompt
            payload = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"parts": [{"text": user}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 4000,
                    "responseMimeType": "application/json",
                },
            }
            r = requests.post(
                self.base_url,
                headers={
                    "Content-Type": "application/json",
                    "X-goog-api-key": str(self.api_key),
                },
                json=payload,
                timeout=450,
            )
            if r.status_code == 200:
                cuerpo = r.json()
                candidates = cuerpo.get("candidates", [])
                if candidates:
                    content = candidates[0].get("content", {})
                    parts = content.get("parts", [])
                    if parts:
                        return parts[0].get("text")
                print("Gemini: respuesta vacía o formato inesperado")
                return None
            print(f"Error HTTP {r.status_code}: {r.text[:300]}")
        except requests.exceptions.ConnectionError:
            print(f"No se puede conectar a Gemini API")
        except Exception as e:
            print(f"Error: {e}")
        return None

def build_provider(modelo=None):
    nombre = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if nombre == "ollama":
        return OllamaProvider(model=modelo)
    if nombre == "nvidia":
        return NvidiaProvider(model=modelo)
    if nombre == "gemini":
        return GeminiProvider(model=modelo)
    raise RuntimeError(f"LLM_PROVIDER='{nombre}' no soportado (use 'ollama', 'nvidia' o 'gemini').")

ESQUEMA_PROMPT = """{
  "demografia": {"edad": int|null, "sexo": "M"|"F"|null, "ocupacion": str|null, "ruralidad": "rural"|"urbano"|null, "municipio": str|null},
  "motivo": str|null,
  "evolucion": {"semanas": number|null, "inicio": "agudo"|"subagudo"|"insidioso"|null, "curso": "episodico"|"intermitente"|"persistente"|"progresivo"|null, "rigidez_matutina_min": int|null, "observaciones": str|null},
  "articulaciones": [{"sitio": "MCF"|"IFP"|"IFD"|"MTF"|"muñeca"|"codo"|"hombro"|"cadera"|"rodilla"|"tobillo"|"columna cervical"|"columna lumbar"|"sacroiliaca"|"temporomandibular"|str, "dedo": int|null, "lado": "izq"|"der"|"bilateral"|null, "dolor": bool|null, "dolor_temporalidad": "actual"|"episodica"|"previa"|null, "hinchazon_referida": bool|null, "sinovitis_objetiva": bool|null, "observaciones": str|null}],
  "sintomas": {"fiebre": {"presente": bool|null, "temporalidad": "actual"|"episodica"|"previa"|null, "observaciones": str|null}, "ojo_rojo": {"presente": bool|null, "temporalidad": "actual"|"episodica"|"previa"|null, "observaciones": str|null}, "diarrea": {"presente": bool|null, "temporalidad": "actual"|"episodica"|"previa"|null, "observaciones": str|null}, "fatiga": {"presente": bool|null, "temporalidad": "actual"|"episodica"|"previa"|null, "observaciones": str|null}},
  "antecedentes": {"enfermedades": [{"nombre": str, "estado": "activa"|"previa"|"resuelta"|null, "observaciones": str|null}], "familiares": [{"parentesco": str|null, "enfermedad": str, "observaciones": str|null}], "gineco": str|null, "toxicos": {"tabaco": {"actual": bool|null, "exfumador": bool|null, "sin_tabaco_desde_anios": number|null, "tiempo_fumando_anios": number|null, "observaciones": str|null}, "alcohol": {"actual": bool|null, "frecuencia": str|null, "observaciones": str|null}, "otras_sustancias": [{"nombre": str, "actual": bool|null, "observaciones": str|null}]}, "alergias": [{"sustancia": str, "reaccion": str|null, "observaciones": str|null}], "cirugias": [{"procedimiento": str, "hace_anios": number|null, "observaciones": str|null}], "exposiciones": [{"agente": str, "duracion_anios": number|null, "temporalidad": "actual"|"previa"|"episodica"|null, "observaciones": str|null}], "observaciones": str|null},
  "medicacion": [{"farmaco": str, "via": "oral"|"topica"|"subcutanea"|"intramuscular"|"intravenosa"|null, "dosis_mg": number|null, "frecuencia": str|null, "estado": "actual"|"previa"|"suspendida"|null, "observaciones": str|null}],
  "signos": {"pa_sis": int|null, "pa_dia": int|null, "fc": int|null, "peso_kg": number|null, "talla_cm": number|null, "observaciones": str|null},
  "laboratorio": {"vsg_mm_h": number|null, "pcr": number|"reactiva"|"no reactiva"|null, "fr": number|"positivo"|"negativo"|null, "anti_ccp_u_ml": number|null, "hb_g_dl": number|null, "creatinina_mg_dl": number|null, "tfg": number|null, "fecha": str|null, "observaciones": str|null},
  "impresion": [{"texto": str, "orden": int, "certeza": "confirmada"|"sospechada"|"posible"|"descartada"|null, "observaciones": str|null}],
  "plan": {"medicamentos": [{"farmaco": str, "via": str|null, "dosis_mg": number|null, "frecuencia_h": number|null, "dias": number|null, "si_se_requiere": bool|null, "dosis_maxima_diaria_mg": number|null, "observaciones": str|null}], "estudios": [str], "derivaciones": [str], "control_semanas": number|null, "observaciones": str|null}
}"""

REGLAS_NORMALIZACION = """REGLAS DE NORMALIZACIÓN:
1. NO inventes datos. Si un dato no aparece, usa null (o [] en listas). Nunca supongas valores "normales".
2. Corrige ortografía, tildes, palabras incompletas, mal escritas o partidas por el OCR
   (ej.: "artritris"->"artritis", "metotrexto"->"metotrexato", "inflamacon"->"inflamación", "rodila"->"rodilla").
   Usa nombres genéricos de fármacos en minúscula (ej.: "Dolex"->"acetaminofén", "MTX"->"metotrexato").
3. Unifica campos con nombres distintos que significan lo mismo
   (ej.: "genero"/"sexo"/"sex" -> sexo; "ciudad"/"municipio"/"procedencia" -> municipio;
   "eritrosedimentación"/"VSG"/"ESR" -> vsg_mm_h; "proteína C reactiva"/"PCR"/"CRP" -> pcr;
   "factor reumatoide"/"FR"/"RA test" -> fr; "anticuerpos anti péptido citrulinado"/"ACPA"/"anti-CCP" -> anti_ccp_u_ml).
4. Expande abreviaturas clínicas analizando el contexto (ej.: "MCF"->"metacarpofalángica", "IFP"->"interfalángica proximal", "IFD"->"interfalángica distal", "MTF"->"metatarsofalángica"). Si no reconoces una abreviatura dejala tal cual. Debe seguir el sigueinte formato de salid "Término Completo (ABR)".
5. Expande siglas y acrónimos médicos (ej.: "AR"->"artritis reumatoide", "HTA"->"hipertensión arterial", "DM"->"diabetes mellitus", "EPOC"->"enfermedad pulmonar obstructiva crónica", "SIDA"->"síndrome de inmunodeficiencia adquirida"). Si no reconoces una sigla dejala tal cual.Si no reconoces una abreviatura dejala tal cual. Debe seguir el sigueinte formato de salid "Término Completo (ABR)".
6. Usa un sitio articular base (MCF, IFP, IFD, MTF, muñeca, etc.) y llena "dedo" solo si el número se especifica.
   Nunca conviertas "MCF de la mano" en MCF1..MCF5. Crea una entrada por sitio/lado; conserva lado bilateral cuando aplique.
   "sinovitis_objetiva" describe el examen físico/imágenes; "hinchazon_referida" describe lo que cuenta el paciente.
7. Conserva temporalidad en síntomas, articulaciones y tratamientos: actual, episódica, previa, suspendida o planificada según el campo.
   Añade "observaciones" con matices textuales importantes. Separa uso actual de antecedentes; no infieras duraciones.
   Si el dolor ocurre durante crisis recurrentes y la persona está fuera de crisis, usa "dolor_temporalidad": "episodica", no "actual".
   Para tabaco, "actual" es consumo vigente; si dejó de fumar, marca "exfumador" y convierte tiempo desde el cese a años solo si consta.
   Marca "sinovitis_objetiva" solo si consta en examen o imagen; la hinchazón que relata el paciente va en "hinchazon_referida".
   Enfermedad crónica controlada sigue "activa". En medicamentos distingue actuales, previos y suspendidos.
   Si el plan indica "si dolor"/PRN, marca "si_se_requiere"; conserva máximos diarios en mg.
8. Unidades: convierte duración clínica a SEMANAS (días/7, meses*4.3, años*52); rigidez matutina a MINUTOS (1 hora = 60);
   dosis a mg (1 g = 1000 mg); frecuencia del plan a horas (c/8h -> 8, cada día -> 24); control a semanas.
   Números con coma decimal -> punto (6,7 -> 6.7). Los valores numéricos van SIN unidades.
9. Booleanos: "sí/refiere/presenta/positivo" -> true; "niega/no/ausente" -> false; no mencionado -> null.
10. No confundas ausencia de mención con negación. Las listas de enfermedades, familiares, alergias, cirugías y exposiciones contienen SOLO hallazgos positivos;
   frases como "niega alergias", "no conoce antecedentes familiares" o "niega cirugías" van en "antecedentes.observaciones", nunca como elementos de las listas.
   En "certeza" distingue sospecha/posibilidad de diagnóstico confirmado.
11. Sexo: "M" o "F". Ruralidad: "rural" si vive en vereda/finca/corregimiento o trabaja en el campo, "urbano" si barrio/ciudad; si no hay pista, null.
12. "motivo": frase corta del motivo de consulta, corregida. "impresion": diagnósticos en el orden en que aparecen.
   En el plan, "estudios" contiene exámenes/procedimientos; valoraciones por especialistas van solo en "derivaciones".
13. Ignora marcadores de anonimización como [NOMBRE], [DOCUMENTO], [ID_NUM], [TELEFONO], [DIRECCION]: no los copies a ningún campo.
14. Si hay varias consultas, usa los datos de la más reciente y conserva los antecedentes de todas.
15. Responde ÚNICAMENTE con un objeto JSON válido (sin ``` ni texto adicional) con exactamente estas llaves.

"""

def construir_prompt(contenido, tipo):
    system = (
        "Eres un asistente experto en estructuración de historias clínicas en español "
        "(Colombia). Conviertes historias clínicas en JSON limpio y normalizado para un modelo de detección "
        "temprana de artritis reumatoide. Eres preciso, no inventas información y respondes solo con JSON."
    )
    if tipo == "pdf":
        origen = ("El siguiente texto proviene de un PDF (posiblemente con errores de OCR) y ya fue anonimizado.")
    else:
        origen = ("El siguiente contenido es un JSON con una historia clínica (ya anonimizado). Sus llaves pueden "
                  "tener nombres distintos, estar en otro idioma, mal escritas o con otra jerarquía: interpreta su "
                  "significado y mapea cada dato al esquema de salida.")
    user = f"""{origen}

ESQUEMA DE SALIDA (tipos permitidos):
{ESQUEMA_PROMPT}

{REGLAS_NORMALIZACION}

CONTENIDO:
<<<
{contenido}
>>>"""
    return system, user

def extraer_json(respuesta):
    if not respuesta:
        return None
    txt = re.sub(r"```(?:json)?", "", respuesta).strip()
    inicio, fin = txt.find("{"), txt.rfind("}")
    if inicio == -1 or fin == -1:
        return None
    bloque = txt[inicio:fin + 1]
    for intento in (bloque, re.sub(r",\s*([}\]])", r"\1", bloque)):  # 2º intento: comas sobrantes
        try:
            return json.loads(intento)
        except json.JSONDecodeError:
            continue
    return None

class ExtractorClinicoLLM:
    """Aplica el prompt, consulta el proveedor y recupera un objeto JSON."""
    def __init__(self, provider, max_chars=None, intentos=2):
        self.provider = provider
        self.max_chars = max_chars or int(os.getenv("MAX_CHARS_LLM", "24000"))
        self.intentos = intentos

    def extraer(self, contenido, tipo):
        contenido = str(contenido)
        if len(contenido) > self.max_chars:
            print(
                f"Contenido largo ({len(contenido)} car.); "
                f"se recorta a {self.max_chars} (MAX_CHARS_LLM)."
            )
            contenido = contenido[:self.max_chars]
        system, user = construir_prompt(contenido, tipo)
        for intento in range(1, self.intentos + 1):
            if DEBUG:
                print("============== DEBUG LLM ==============")
                print("DEBUG System Prompt:", system)
                print("DEBUG User Prompt:", user)
            respuesta = self.provider.send(system, user)
            if DEBUG:
                print("DEBUG respuesta LLM:", respuesta)
            data = extraer_json(respuesta)
            if isinstance(data, dict):
                return data
            if not respuesta or not respuesta.strip():
                print("El proveedor devolvió una respuesta vacía.")
            else:
                print("El proveedor devolvió contenido que no se pudo interpretar como un objeto JSON.")
            print(f"Respuesta no válida (intento {intento}/{self.intentos}).")
        return None
