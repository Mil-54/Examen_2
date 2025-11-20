import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import io
import numpy as np
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.http import HttpResponse

# ---------------------------------------------------------
# 1. API DE CÁLCULO (Sin cambios)
# ---------------------------------------------------------
class SigmoidShiftView(APIView):
    def post(self, request):
        try:
            data = request.data
            x = float(data.get('x', 0))
            bias = float(data.get('bias', 0))
        except (ValueError, TypeError):
            return Response({"error": "Error numérico"}, status=400)

        sigmoid = 1 / (1 + np.exp(-(x - bias)))
        cat = "Clase 1 (Azul)" if sigmoid >= 0.5 else "Clase 0 (Rojo)"

        return Response({
            "x": x, "bias": bias, "prob": round(sigmoid, 4), "class": cat
        }, status=200)


# ---------------------------------------------------------
# 2. API GRÁFICA CON DATASET (¡NUEVO!)
# ---------------------------------------------------------
class SigmoidPlotView(APIView):
    def get(self, request):
        try:
            bias = float(request.query_params.get('bias', 0))
            # Rango fijo para ver bien los datos
            x_range = 10 
        except ValueError:
             return HttpResponse("Error en params", status=400)

        # --- A. GENERAR DATASET SIMULADO (Tipo creditcard.csv) ---
        # Imaginemos que elegimos la columna 'V14' del CSV.
        # Grupo 0 (Rojo/Fraude): Centrado en -3
        # Grupo 1 (Azul/Normal): Centrado en +3
        np.random.seed(42) # Semilla para que los puntos no se muevan al recargar
        
        # Datos Clase 0 (20 puntos)
        data_0_x = np.random.normal(-3, 1.5, 20) 
        data_0_y = np.zeros(20) # Todos valen 0 en el eje Y

        # Datos Clase 1 (20 puntos)
        data_1_x = np.random.normal(3, 1.5, 20)
        data_1_y = np.ones(20)  # Todos valen 1 en el eje Y

        # --- B. GENERAR CURVAS ---
        x_vals = np.linspace(-x_range, x_range, 200)
        y_sig = 1 / (1 + np.exp(-(x_vals - bias)))

        # --- C. DIBUJAR ---
        plt.figure(figsize=(10, 6))
        plt.title(f'Separabilidad de Datos (Bias = {bias})')
        
        # 1. Dibujar los PUNTOS del Dataset (Scatter Plot)
        # Clase 0 en Rojo (abajo)
        plt.scatter(data_0_x, data_0_y, color='red', s=100, alpha=0.7, edgecolors='k', label='Clase 0 (Ej. Fraude)')
        # Clase 1 en Azul (arriba)
        plt.scatter(data_1_x, data_1_y, color='blue', s=100, alpha=0.7, edgecolors='k', label='Clase 1 (Ej. Normal)')

        # 2. Dibujar la Sigmoide
        plt.plot(x_vals, y_sig, 'k-', linewidth=3, label=f'Sigmoide (Frontera)')

        # 3. Línea de Frontera de Decisión (Donde cruza 0.5)
        plt.axvline(x=bias, color='green', linestyle='--', label=f'Frontera (x={bias})')
        plt.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)

        plt.legend(loc='center right')
        plt.grid(True, alpha=0.3)
        plt.xlabel('Variable (ej. V14)')
        plt.ylabel('Probabilidad / Clase')
        plt.ylim(-0.2, 1.2) # Espacio extra arriba y abajo

        # --- D. GUARDAR Y ENVIAR ---
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        plt.close()
        buffer.seek(0)
        return HttpResponse(buffer.getvalue(), content_type='image/png')


# ---------------------------------------------------------
# 3. DASHBOARD (Sin cambios, solo texto actualizado)
# ---------------------------------------------------------
class SigmoidDashboardView(APIView):
    def get(self, request):
        html_content = """
        <!DOCTYPE html>
        <html lang="es">
        <head>
            <meta charset="UTF-8">
            <title>Dataset vs Sigmoide</title>
            <style>
                body { font-family: sans-serif; text-align: center; padding: 20px; background: #f4f4f9; }
                .card { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 10px rgba(0,0,0,0.1); display: inline-block; }
                input[type=range] { width: 300px; margin: 20px 0; }
                .bias-val { color: #007bff; font-weight: bold; font-size: 1.2em; }
                /* Añadimos una clase para indicar carga */
                .loading { opacity: 0.5; }
            </style>
        </head>
        <body>
            <div class="card">
                <h2>Entrenando la Neurona (Bias)</h2>
                <p>Mueve el slider y <b>suéltalo</b> para actualizar la gráfica.</p>
                
                <label>Bias Actual: <span id="biasVal" class="bias-val">0</span></label><br>
                
                <input type="range" id="biasSlider" min="-8" max="8" step="0.5" value="0" onchange="updatePlot()" oninput="updateTextOnly()">
                
                <br>
                <img id="sigmoidImg" src="/api/sigmoid-plot/?bias=0" width="700">
                <p id="statusText" style="font-size:0.8em; color:gray;">Listo.</p>
            </div>

            <script>
                // Función ligera: Solo actualiza el número mientras mueves
                function updateTextOnly() {
                    const bias = document.getElementById('biasSlider').value;
                    document.getElementById('biasVal').innerText = bias;
                }

                // Función pesada: Pide la imagen al servidor cuando sueltas el slider
                function updatePlot() {
                    const bias = document.getElementById('biasSlider').value;
                    const img = document.getElementById('sigmoidImg');
                    const status = document.getElementById('statusText');
                    
                    // Efecto visual de carga
                    img.classList.add('loading');
                    status.innerText = "Procesando imagen en el servidor...";

                    // CAMBIO 2: Agregamos &t=tiempo para evitar que el navegador guarde caché
                    const timestamp = new Date().getTime();
                    img.src = `/api/sigmoid-plot/?bias=${bias}&t=${timestamp}`;
                    
                    // Cuando la imagen termine de cargar, quitamos el efecto
                    img.onload = function() {
                        img.classList.remove('loading');
                        status.innerText = "Gráfica actualizada.";
                    }
                }
            </script>
        </body>
        </html>
        """
        return HttpResponse(html_content)