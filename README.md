# Pipeline de preprocesamiento clínico

## Módulos
- `main.py`: entrada y orquestación.
- `extraccion.py`: lectura PDF/OCR y JSON.
- `preprocesamiento.py`: anonimización, normalización, esquema y coordinación clínica.
- `llm.py`: proveedores, prompts, parser y extracción semántica.

## Instalación
```bash
pip install -r requirements.txt
# Solo si se procesarán PDF/OCR:
pip install -r requirements-ocr.txt
# Solo si se usará NVIDIA NIM:
pip install -r requirements-nvidia.txt
```
Tesseract OCR debe estar instalado en el sistema y contar con el idioma español (`spa`). Los extras de OCR y NVIDIA son opcionales; Ollama solo necesita las dependencias base.

## Configuración `.env`
```env
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1:8b
OLLAMA_BASE_URL=http://localhost:11434/api/chat
OLLAMA_THINK=false
DEBUG=false
ANON_SALT=CAMBIA_ESTO_POR_UN_SECRETO_LARGO
MAX_CHARS_LLM=24000
```
La aplicación Ollama debe estar abierta y el modelo descargado:

```bash
ollama pull qwen3.5:4b
```

Para NVIDIA NIM, usa `LLM_PROVIDER=nvidia`, define `NVIDIA_API_KEY` e instala `requirements-nvidia.txt`. `TESSERACT_DIR` solo se necesita para PDF/OCR cuando Tesseract no se detecta automáticamente.
`OLLAMA_THINK=false` evita que los tokens de razonamiento consuman la generación sin producir el JSON final; puedes usar `low` si deseas activar razonamiento.
`DEBUG=true` imprime registros de entrada, texto preparado, prompt y respuesta del LLM para depuración; déjalo en `false` durante el procesamiento normal de historias clínicas.

## Prueba rápida: JSON con Ollama

El modo se selecciona por la extensión `.json`; no hay que añadir un flag. Para probar una historia del lote local sin procesar las 115, crea un JSON temporal con el primer registro:

```bash
./.venv/bin/python -c 'import json; from pathlib import Path; datos=json.loads(Path("Datos/lote_005_sinteticos_115.json").read_text(encoding="utf-8")); Path("/tmp/nota_prueba.json").write_text(json.dumps(datos[0], ensure_ascii=False), encoding="utf-8")'
./.venv/bin/python main.py /tmp/nota_prueba.json --salida ./datos_clinicos/prueba
```

El resultado estructurado se guarda como `nota_prueba_out.json` en `datos_clinicos/prueba/`. Si un archivo contiene un registro, el archivo guarda un objeto JSON; si contiene varios, guarda una lista JSON con los resultados válidos en el orden de entrada. El pipeline procesa todos los registros del archivo.

## Ejecución
```bash
./.venv/bin/python main.py ./entrada/historia.json --salida ./datos_clinicos/salida
./.venv/bin/python main.py ./entrada --salida ./datos_clinicos/salida
./.venv/bin/python main.py ./entrada/historia.pdf --solo-texto
./.venv/bin/python main.py ./entrada --modelo qwen3.5:4b --forzar-ocr
```

Una entrada `.json` puede ser un objeto o una lista de objetos. Se genera un archivo `<nombre_original>_out.json` por archivo de entrada; si el registro fuente incluye `etiqueta` (`AR` o `NO AR`), esta se añade al final de cada registro de salida y se excluye del prompt del LLM.

## Temporalidad y observaciones clínicas

Los campos que pueden cambiar con el tiempo distinguen estado actual, antecedente, episodio o plan, según corresponda. Los campos `observaciones` conservan matices importantes en texto libre; duraciones desconocidas quedan en `null` y no se infieren.

Por ejemplo, «dejó de fumar hace cinco años» se estructura así:

```json
"tabaco": {
  "actual": false,
  "exfumador": true,
  "sin_tabaco_desde_anios": 5,
  "tiempo_fumando_anios": null,
  "observaciones": "Dejó de fumar hace cinco años."
}
```

La misma distinción se usa en síntomas, hallazgos articulares, antecedentes, medicación e impresión diagnóstica. Las articulaciones separan hinchazón referida de sinovitis observada; el plan admite uso condicional y dosis máxima diaria. También se conservan alergias, cirugías y exposiciones.

Las listas de antecedentes contienen solo hallazgos positivos. Las negaciones explícitas se guardan en `antecedentes.observaciones`; las valoraciones por especialistas se colocan en `plan.derivaciones`, separadas de los exámenes de `plan.estudios`.



## CASO DE PRUEBA lote_prueba.json:

En la ejecucion de prueba para un Llama3.1:7B se ejecuto con:

```bash
./.venv/bin/python main.py ./Datos/lote_prueba.json --salida ./datos_clinicos/prueba
```