import os
import cv2
import time
import threading
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from deepface import DeepFace
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import tensorflow as tf 

# --- CONFIGURACIÓN DE ENTORNO ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['QT_QPA_PLATFORM'] = 'xcb' # Fix para Linux/Wayland

class AnalizadorEmociones:
    def __init__(self):
        self.cap = None
        self.stopped = False
        self.is_paused = False # Bandera para controlar el Play/Pausa
        self.historial = []
        self.traductor = {
            "angry": "Enojo", "disgust": "Disgusto", "fear": "Miedo", 
            "happy": "Felicidad", "sad": "Tristeza", "surprise": "Sorpresa", "neutral": "Neutral"
        }
        self.frame = None
        self.frame_para_ia = None 
        self.info_display = {"label": "Cargando...", "color": (255, 255, 255), "bbox": None, "conf": 0, "accuracy_text": ""}
        
        # Variables de control para no re-analizar el mismo frame pausado infinitamente
        self.ultimo_frame_analizado = None

        self.configurar_hardware()

    def configurar_hardware(self):
        """Ajusta los parámetros según el hardware detectado."""
        gpus = tf.config.list_physical_devices('GPU')
        
        if len(gpus) > 0:
            print("GPU Dedicada detectada. Activando Modo Alto Rendimiento.")
            self.hardware_limitado = False
            self.skip_frames = 3 # Analiza casi todo
            self.escala_ia = 1.0 # Resolución completa
            self.status_hw = "Modo: GPU"
        else:
            print("Modo CPU. Optimizando pipeline asíncrono.")
            self.hardware_limitado = True
            # Bajamos el skip para analizar MAS frames en video, pero...
            self.skip_frames = 4 
            # ...reducimos un poco la escala interna para que la CPU lo soporte sin lag
            self.escala_ia = 0.7 
            self.status_hw = "Modo: CPU Optimizado"

    def aplicar_mejoras(self, frame, gamma=1.5):
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        frame_gamma = cv2.LUT(frame, table)
        lab = cv2.cvtColor(frame_gamma, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def procesar_ia(self):
        """Hilo dedicado a la inferencia de DeepFace."""
        frame_count = 0
        
        while not self.stopped:
            if self.frame_para_ia is None:
                time.sleep(0.01)
                continue
            
            # OPTIMIZACIÓN DE HARDWARE: Si está en pausa y ya analizamos este frame, a dormir.
            frame_id = id(self.frame_para_ia)
            if self.is_paused and frame_id == self.ultimo_frame_analizado:
                # 0.1 segundos relaja la CPU por completo
                time.sleep(0.1) 
                continue

            frame_count += 1
            # Si está pausado, forzamos el análisis de ese frame. Si no, respetamos el skip_frames.
            if self.is_paused or (frame_count % self.skip_frames == 0):
                img_ml = self.frame_para_ia.copy()
                
                # Optimización para hardware limitado: Redimensionar antes de la mejora
                if self.escala_ia < 1.0:
                    alto, ancho = img_ml.shape[:2]
                    img_ml = cv2.resize(img_ml, (int(ancho * self.escala_ia), int(alto * self.escala_ia)))

                img_ml = self.aplicar_mejoras(img_ml)
                
                try:
                    res = DeepFace.analyze(img_ml, actions=['emotion'], 
                                           enforce_detection=False, 
                                           detector_backend='retinaface', 
                                           silent=True)
                    
                    resultado = res[0] if isinstance(res, list) else res
                    emo_en = resultado['dominant_emotion']
                    emo_es = self.traductor.get(emo_en, "???")
                    conf = resultado['emotion'][emo_en]
                    
                    color = (0, 255, 0) if conf > 60 else (0, 255, 255) if conf > 30 else (0, 165, 255)
                    region = resultado['region']
                    
                    # Ajustar las coordenadas del bounding box si escalamos la imagen
                    if self.escala_ia < 1.0:
                        factor = 1.0 / self.escala_ia
                        x = int(region['x'] * factor)
                        y = int(region['y'] * factor)
                        w = int(region['w'] * factor)
                        h = int(region['h'] * factor)
                    else:
                        x, y, w, h = region['x'], region['y'], region['w'], region['h']
                    
                    self.info_display = {
                        "label": f"{emo_es}",
                        "conf": conf,
                        "accuracy_text": f"Confianza: {conf:.2f}%",
                        "color": color,
                        "bbox": (x, y, w, h)
                    }
                    self.historial.append(emo_es)
                    self.ultimo_frame_analizado = frame_id
                except Exception as e:
                    pass
            else:
                time.sleep(0.01)

    def iniciar_analisis(self, fuente):
        self.cap = cv2.VideoCapture(fuente)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "No se pudo abrir la fuente de video.")
            return

        self.stopped = False
        self.is_paused = False
        threading.Thread(target=self.procesar_ia, daemon=True).start()

        win_name = "COMIA 2026 - Analizador"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        # Usamos un delay de ~30ms para que los videos se reproduzcan a una velocidad natural
        delay_reproduccion = 30 if isinstance(fuente, str) else 1

        while True:
            if not self.is_paused:
                ret, frame_leido = self.cap.read()
                if not ret: break # Fin del video
                self.frame = frame_leido
                self.frame_para_ia = self.frame

            # Buffer de dibujo para no sobreescribir el frame original al pausar
            frame_display = self.frame.copy() if self.frame is not None else None

            if frame_display is not None:
                if self.info_display["bbox"]:
                    try:
                        x, y, w, h = self.info_display["bbox"]
                        color = self.info_display["color"]
                        conf = self.info_display.get("conf", 0)
                        acc_text = self.info_display.get("accuracy_text", "")

                        cv2.rectangle(frame_display, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(frame_display, self.info_display["label"], (x, y-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        
                        bar_width = int((w * conf) / 100)
                        cv2.rectangle(frame_display, (x, y + h + 10), (x + w, y + h + 15), (50, 50, 50), -1) 
                        cv2.rectangle(frame_display, (x, y + h + 10), (x + bar_width, y + h + 15), color, -1) 
                        
                        cv2.putText(frame_display, acc_text, (x, y + h + 35), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    except:
                        pass

                # HUD de Telemetría y Controles
                estado_reproduccion = "PAUSADO" if self.is_paused else "REPRODUCIENDO"
                color_estado = (0, 0, 255) if self.is_paused else (0, 255, 0)
                
                # Lógica para mostrar visualmente si la IA está descansando
                ia_descansando = self.is_paused and id(self.frame_para_ia) == getattr(self, 'ultimo_frame_analizado', None)
                estado_ia = "IA: REPOSO (CPU 0%)" if ia_descansando else "IA: ANALIZANDO..."
                color_ia = (255, 165, 0) if ia_descansando else (0, 255, 255)
                
                cv2.putText(frame_display, f"[{estado_reproduccion}] ESPACIO: Play/Pausa | Q: Salir", 
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_estado, 2)
                
                # Imprimir el estado del hardware, resolución y estado de la IA
                cv2.putText(frame_display, f"{self.status_hw} | Skips: {self.skip_frames} | Res: {int(self.escala_ia*100)}% | {estado_ia}", 
                            (10, frame_display.shape[0] - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_ia, 1)

                cv2.imshow(win_name, frame_display)

            # Controles de teclado
            key = cv2.waitKey(delay_reproduccion) & 0xFF
            if key == ord('q'): 
                break
            elif key == 32 or key == ord('p'): # Tecla Espacio o 'p' para pausar
                self.is_paused = not self.is_paused

        self.stopped = True
        self.cap.release()
        cv2.destroyAllWindows()
        self.generar_reporte()

    def generar_reporte(self):
        if self.historial:
            wc = WordCloud(width=800, height=400, background_color='black').generate(" ".join(self.historial))
            plt.figure(figsize=(10, 5))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis("off")
            plt.title("Reporte de Emociones - COMIA 2026")
            plt.show()

# --- INTERFAZ TKINTER ---
def lanzar_menu():
    app = AnalizadorEmociones()
    
    root = tk.Tk()
    root.title("Selector de Fuente")
    root.geometry("300x200")

    label = tk.Label(root, text="¿Qué deseas analizar?", font=("Arial", 12))
    label.pack(pady=20)

    btn_cam = tk.Button(root, text="Usar Cámara Live", width=20, 
                        command=lambda: [root.destroy(), app.iniciar_analisis(0)])
    btn_cam.pack(pady=5)

    def seleccionar_archivo():
        ruta = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mkv")])
        if ruta:
            root.destroy()
            app.iniciar_analisis(ruta)

    btn_file = tk.Button(root, text="Cargar Grabación (Video)", width=20, command=seleccionar_archivo)
    btn_file.pack(pady=5)

    root.mainloop()

if __name__ == "__main__":
    lanzar_menu()