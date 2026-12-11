import os
import numpy as np
from PIL import Image
import gradio as gr
import tensorflow as tf

IMG_SIZE = (150, 150)
RUTA_PERROS_GATOS = "modelo_perros_gatos.keras"
RUTA_CARROS_MOTOS = "modelo_carros_motos.keras"


def cargar_modelo(ruta: str):
    if not os.path.exists(ruta):
        return None
    try:
        return tf.keras.models.load_model(ruta)
    except Exception:
        return None


modelo_perros_gatos = cargar_modelo(RUTA_PERROS_GATOS)
modelo_carros_motos = cargar_modelo(RUTA_CARROS_MOTOS)


def _preparar_imagen(imagen: Image.Image) -> np.ndarray:
    img_rgb = imagen.convert("RGB").resize(IMG_SIZE)
    return np.expand_dims(np.array(img_rgb, dtype=np.float32), axis=0)


def _porcentajes_color(imagen_pil: Image.Image) -> dict[str, float]:
    arr = np.array(imagen_pil.convert("RGB").resize((120, 120)), dtype=np.float32)
    pixeles = arr.reshape(-1, 3)

    r, g, b = pixeles[:, 0], pixeles[:, 1], pixeles[:, 2]
    brillo = pixeles.mean(axis=1)
    saturacion = np.max(pixeles, axis=1) - np.min(pixeles, axis=1)

    blanco = (brillo > 195) & (saturacion < 35)
    negro = (brillo < 50) & (saturacion < 40)
    gris = (~blanco) & (~negro) & (saturacion < 28)

    cromaticos = (~blanco) & (~negro) & (~gris)
    rojo = cromaticos & (r > g + 30) & (r > b + 30)
    naranja = cromaticos & (r > 150) & (g >= 65) & (g < 185) & (b < 90) & (r > g)
    amarillo = cromaticos & (r > 140) & (g > 130) & (b < 110) & (np.abs(r - g) < 70)
    verde = cromaticos & (g > r + 18) & (g > b + 12)
    azul = cromaticos & (b > r + 18) & (b > g + 8)
    morado = cromaticos & (r > 70) & (b > 70) & (g < np.minimum(r, b) - 15)

    return {
        "rojo": float(np.mean(rojo) * 100.0),
        "naranja": float(np.mean(naranja) * 100.0),
        "amarillo": float(np.mean(amarillo) * 100.0),
        "verde": float(np.mean(verde) * 100.0),
        "azul": float(np.mean(azul) * 100.0),
        "morado": float(np.mean(morado) * 100.0),
        "blanco": float(np.mean(blanco) * 100.0),
        "negro": float(np.mean(negro) * 100.0),
        "gris": float(np.mean(gris) * 100.0),
    }


def clasificar_perro_o_gato(imagen_pil: Image.Image, umbral: float) -> str:
    if modelo_perros_gatos is None:
        return (
            f"No se encontró '{RUTA_PERROS_GATOS}' en la carpeta del proyecto. "
            "Entrénalo en Colab y cópialo aquí."
        )
    # Orden alfabético: 0 = Cat, 1 = Dog
    prob_perro = float(np.clip(np.squeeze(modelo_perros_gatos.predict(_preparar_imagen(imagen_pil), verbose=0)), 0.0, 1.0))
    if prob_perro >= umbral:
        return f"Esto es un perro (Probabilidad perro: {prob_perro * 100:.2f}%)"
    prob_gato = 1.0 - prob_perro
    return f"Esto es un gato (Probabilidad gato: {prob_gato * 100:.2f}%)"


def clasificar_carro_o_moto(imagen_pil: Image.Image, umbral: float) -> str:
    if modelo_carros_motos is None:
        return (
            f"No se encontró '{RUTA_CARROS_MOTOS}' en la carpeta del proyecto. "
            "Entrénalo en Colab y cópialo aquí."
        )
    # Orden alfabético: 0 = Cars, 1 = Motorcycles
    prob_moto = float(np.clip(np.squeeze(modelo_carros_motos.predict(_preparar_imagen(imagen_pil), verbose=0)), 0.0, 1.0))
    if prob_moto >= umbral:
        return f"Esto es una moto (Probabilidad moto: {prob_moto * 100:.2f}%)"
    prob_carro = 1.0 - prob_moto
    return f"Esto es un carro (Probabilidad carro: {prob_carro * 100:.2f}%)"


def detectar_color_principal(imagen_pil: Image.Image) -> str:
    colores = _porcentajes_color(imagen_pil)
    nombres_es = {
        "rojo": "Este es color rojo",
        "naranja": "Este es color naranja",
        "amarillo": "Este es color amarillo",
        "verde": "Este es color verde",
        "azul": "Este es color azul",
        "morado": "Este es color morado",
        "blanco": "Este es color blanco",
        "negro": "Este es color negro",
        "gris": "Este es color gris",
    }

    cromaticos = {
        k: colores[k]
        for k in ("rojo", "naranja", "amarillo", "verde", "azul", "morado")
    }
    mejor_cromatico, pct_cromatico = max(cromaticos.items(), key=lambda x: x[1])
    if pct_cromatico >= 15.0:
        return f"{nombres_es[mejor_cromatico]} ({pct_cromatico:.1f}%)"

    mejor_general, pct_general = max(colores.items(), key=lambda x: x[1])
    return f"{nombres_es[mejor_general]} ({pct_general:.1f}%)"


def ejecutar_prediccion(modo: str, imagen: Image.Image, umbral: float):
    if imagen is None:
        return "Sube una imagen primero", None

    try:
        img_limpia = imagen.convert("RGB")
        if modo == "Perros y Gatos":
            texto = clasificar_perro_o_gato(img_limpia, umbral)
        elif modo == "Carros y Motos":
            texto = clasificar_carro_o_moto(img_limpia, umbral)
        elif modo == "Detección de Colores":
            texto = detectar_color_principal(img_limpia)
        else:
            texto = "Selecciona una opción válida"

        return texto, img_limpia
    except Exception:
        return "No se pudo analizar la imagen, prueba con otra foto", imagen


with gr.Blocks(title="Clasificador de Imágenes") as demo:
    gr.Markdown("## Clasificador de Imágenes")

    with gr.Row():
        with gr.Column():
            selector_modo = gr.Dropdown(
                choices=[
                    "Perros y Gatos",
                    "Carros y Motos",
                    "Detección de Colores",
                ],
                value="Perros y Gatos",
                label="Selecciona la función",
            )
            umbral_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.5,
                step=0.05,
                label="Umbral de decisión",
            )
            entrada_imagen = gr.Image(type="pil", label="Sube tu imagen")
            boton_predecir = gr.Button("Predecir", variant="primary")

        with gr.Column():
            salida_texto = gr.Textbox(
                label="Resultado",
                lines=2,
                interactive=False,
            )
            salida_imagen = gr.Image(type="pil", label="Imagen analizada")

    boton_predecir.click(
        fn=ejecutar_prediccion,
        inputs=[selector_modo, entrada_imagen, umbral_slider],
        outputs=[salida_texto, salida_imagen],
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)