"""Punto de entrada y orquestación del pipeline."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

from extraccion import ProcesadorJSON, ProcesadorOCR
from llm import DesconexionLLM, ExtractorClinicoLLM, build_provider
from preprocesamiento import PreprocesadorClinico

DEFAULT_SALIDA = BASE_DIR / "datos_clinicos" / "salida"


class PipelineHistoriasClinicas:
    def __init__(self, salida=DEFAULT_SALIDA, modelo=None, forzar_ocr=False,
                 solo_texto=False, tesseract_dir=None):
        self.salida = Path(salida)
        self.salida.mkdir(parents=True, exist_ok=True)
        self.solo_texto = solo_texto
        self.historias_ultimo_archivo = 0
        self.historias_procesadas = 0
        self.ocr = ProcesadorOCR(
            forzar_ocr=forzar_ocr, tesseract_dir=tesseract_dir
        )
        self.json = ProcesadorJSON()

        extractor_llm = None
        if not solo_texto:
            extractor_llm = ExtractorClinicoLLM(build_provider(modelo))
        self.preprocesador = PreprocesadorClinico(extractor_llm)

    def _extraer(self, path):
        extension = Path(path).suffix.lower()
        if extension == ".pdf":
            return self.ocr.extraer(path)
        if extension == ".json":
            return self.json.extraer(path)
        raise ValueError(f"Formato no soportado: {Path(path).name}")

    def procesar(self, path):
        path = Path(path)
        registros = self._extraer(path)
        guardados = []
        resultados = []
        self.historias_ultimo_archivo = 0
        try:
            for fuente in registros:
                registro = self.preprocesador.preparar(fuente)
                if self.solo_texto:
                    destino = self.salida / f"{registro['id']}_anonimizado.txt"
                    destino.write_text(registro["contenido_llm"], encoding="utf-8")
                    guardados.append(destino)
                    self.historias_ultimo_archivo += 1
                    self.historias_procesadas += 1
                else:
                    salida = self.preprocesador.estructurar(registro)
                    if salida is None:
                        print(f"No se pudo estructurar {path.name} (registro {registro['meta']['registro']}).")
                        continue
                    resultados.append(salida)
                    self.historias_ultimo_archivo += 1
        finally:
            # lo ya procesado se guarda en vez de perderse.
            if resultados:
                destino = self.salida / f"{path.stem}_out.json"
                contenido = resultados[0] if len(resultados) == 1 else resultados
                destino.write_text(json.dumps(contenido, ensure_ascii=False, indent=2), encoding="utf-8")
                guardados.append(destino)
                self.historias_procesadas += len(resultados)
            for destino in guardados:
                print(f"Guardado: {destino}")
        return guardados


def main():
    parser = argparse.ArgumentParser(
        description="Preprocesamiento de historias clínicas PDF/JSON a JSON estructurado."
    )
    parser.add_argument("entrada", help="Archivo .pdf/.json o carpeta con varios")
    parser.add_argument("--salida", default=str(DEFAULT_SALIDA))
    parser.add_argument("--modelo", default=None)
    parser.add_argument("--forzar-ocr", action="store_true")
    parser.add_argument("--solo-texto", action="store_true")
    parser.add_argument("--tesseract-dir", default=None)
    args = parser.parse_args()

    entrada = Path(args.entrada)
    if entrada.is_dir():
        archivos = sorted(p for p in entrada.iterdir() if p.suffix.lower() in {".pdf", ".json"})
    elif entrada.exists():
        archivos = [entrada]
    else:
        parser.error(f"No existe la ruta de entrada: {entrada}")

    pipeline = PipelineHistoriasClinicas(
        salida=args.salida, modelo=args.modelo, forzar_ocr=args.forzar_ocr,
        solo_texto=args.solo_texto, tesseract_dir=args.tesseract_dir
    )
    for archivo in archivos:
        try:
            pipeline.procesar(archivo)
        except DesconexionLLM as error:
            print(f"\n{error}\nLote detenido en {archivo.name} "
                  f"({pipeline.historias_ultimo_archivo} historia(s) de ese archivo guardadas). "
                  "Revise el proveedor y vuelva a ejecutar desde ese archivo.", file=sys.stderr)
            break
        except Exception as error:
            print(f"Error procesando {archivo.name}: {error}", file=sys.stderr)
    print(f"\n{pipeline.historias_procesadas} historia(s) procesada(s) -> {args.salida}")


if __name__ == "__main__":
    main()
