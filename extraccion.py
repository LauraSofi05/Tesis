"""Recuperación de contenido fuente desde documentos PDF y JSON.
"""
from __future__ import annotations
import json
import os
import re
import shutil
import unicodedata
from pathlib import Path

DEBUG = os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}


class PDFTextExtractor:
    """
    - Renderiza las páginas en memoria (no deja imágenes de pacientes en disco).
    - Si el PDF ya trae texto digital, lo usa directamente.
    """
    MIN_CHARS_TEXTO_DIGITAL = 80  # por página, para considerar que hay capa de texto

    def __init__(self, zoom=2.0, forzar_ocr=False, tesseract_dir=None):
        self.zoom = zoom
        self.forzar_ocr = forzar_ocr
        configurado = tesseract_dir or os.getenv("TESSERACT_DIR")
        if configurado:
            ruta = Path(configurado)
            if ruta.is_dir():
                ejecutable = "tesseract.exe" if os.name == "nt" else "tesseract"
                self.tesseract_cmd = str(ruta / ejecutable)
            else:
                self.tesseract_cmd = str(ruta)
        else:
            self.tesseract_cmd = shutil.which("tesseract") or "tesseract"
        tessdata = Path(self.tesseract_cmd).parent / "tessdata"
        if tessdata.is_dir():
            os.environ.setdefault("TESSDATA_PREFIX", str(tessdata))

    # preprocesamiento 
    @staticmethod
    def preprocess_image(img_gray):
        import cv2
        import numpy as np
        from PIL import Image, ImageEnhance

        img_binary = cv2.adaptiveThreshold(
            img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, blockSize=11, C=2,
        )

        # Corrección de inclinación 
        coords = np.column_stack(np.where(img_binary == 0))
        if len(coords) > 50:
            angle = cv2.minAreaRect(coords.astype(np.float32))[2]
            if angle < -45:
                angle = 90 + angle
            elif angle > 45:
                angle = angle - 90
            if 0.5 < abs(angle) <= 10:  # evita rotaciones absurdas
                h, w = img_binary.shape
                M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                img_binary = cv2.warpAffine(
                    img_binary, M, (w, h),
                    borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC,
                )

        img_denoised = cv2.fastNlMeansDenoising(
            img_binary, h=10, templateWindowSize=7, searchWindowSize=21
        )

        pil_img = Image.fromarray(img_denoised)
        pil_img = ImageEnhance.Contrast(pil_img).enhance(1.3)
        pil_img = ImageEnhance.Sharpness(pil_img).enhance(1.2)
        pil_img = ImageEnhance.Brightness(pil_img).enhance(1.2)

        w, h = pil_img.size
        if w < 1000 or h < 1000:
            factor = max(1000 / w, 1000 / h)
            pil_img = pil_img.resize((int(w * factor), int(h * factor)),
                                     Image.Resampling.LANCZOS)
        result = np.array(pil_img)
        pil_img.close()
        return result

    def _ocr_page(self, page):
        import cv2
        import fitz
        import numpy as np
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

        pix = page.get_pixmap(matrix=fitz.Matrix(self.zoom, self.zoom))
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        elif pix.n == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            img = img[:, :, 0].copy()
        pix = None

        processed = self.preprocess_image(img)
        config = "--psm 11 --oem 1 --dpi 300"
        try:
            return pytesseract.image_to_string(processed, config=config, lang="spa")
        except Exception as e:
            print(f" Error OCR: {e}")
            return ""

    def extract(self, pdf_path):
        """Devuelve (texto, metodo) donde metodo es 'texto_digital', 'ocr'"""
        import fitz

        doc = fitz.open(pdf_path)
        textos, metodos = [], set()
        try:
            for i, page in enumerate(doc):
                print(f"   Página {i + 1}/{len(doc)}: ", end="", flush=True)
                texto = "" if self.forzar_ocr else page.get_text("text")
                if len(texto.strip()) >= self.MIN_CHARS_TEXTO_DIGITAL:
                    metodos.add("texto_digital")
                    print(f"texto digital ({len(texto)} car.)")
                else:
                    texto = self._ocr_page(page)
                    metodos.add("ocr")
                    print(f"OCR ({len(texto)} car.)")
                textos.append(texto)
        finally:
            doc.close()
        metodo = metodos.pop() if len(metodos) == 1 else "mixto"
        return limpiar_texto_ocr("\n".join(textos)), metodo

def limpiar_texto_ocr(texto):
    """Limpieza básica previa al LLM (guiones blandos, palabras partidas, espacios repetidos, basura típica de OCR)."""
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.replace("\u00ad", "")                    # guiones blandos
    texto = re.sub(r"(\w)-\n(\w)", r"\1\2", texto)        # palabras partidas por guion
    texto = re.sub(r"[ \t\u00a0]+", " ", texto)            # espacios repetidos
    texto = re.sub(r"[|_~`¬]{2,}", " ", texto)             # basura típica de OCR
    texto = re.sub(r"\n\s*\n+", "\n", texto)               # líneas vacías
    return texto.strip()

class ProcesadorOCR:
    """Adaptador de PDF: devuelve registros con contrato común."""
    def __init__(self, forzar_ocr=False, zoom=2.0, tesseract_dir=None):
        self.extractor = PDFTextExtractor(
            zoom=zoom, forzar_ocr=forzar_ocr, tesseract_dir=tesseract_dir
        )

    def extraer(self, path):
        path = Path(path)
        print(f"\n PDF: {path.name}")
        texto, metodo = self.extractor.extract(str(path))
        return [{
            "contenido": texto,
            "fuente": "pdf",
            "metodo_extraccion": metodo,
            "registro": 0,
        }]


class ProcesadorJSON:
    """Lee objetos JSON o listas de objetos sin alterar su contenido."""
    def extraer(self, path):
        path = Path(path)
        print(f"\n JSON: {path.name}")
        with path.open("r", encoding="utf-8") as archivo:
            datos = json.load(archivo)
        registros = datos if isinstance(datos, list) else [datos]
        if DEBUG:
            print("============== DEBUG EXTRA ==============")
            print("DEBUG registros JSON:", registros)
        salida = []
        for indice, registro in enumerate(registros):
            if not isinstance(registro, dict):
                raise ValueError(
                    f"El registro JSON {indice} debe ser un objeto; "
                    f"se recibió {type(registro).__name__}."
                )
            salida.append({
                "contenido": registro,
                "fuente": "json",
                "metodo_extraccion": "json",
                "registro": indice,
            })
        return salida
