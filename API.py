from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import numpy as np


class SigmoidShiftView(APIView):
    """
    API para calcular una sigmoide desplazada (bias) en el eje X.
    Demuestra cómo el bias cambia la frontera de decisión.
    """

    def post(self, request):
        # 1. Obtener datos del request
        try:
            data = request.data
            x_input = float(data.get("x", 0))  # El valor en el eje X
            bias = float(data.get("bias", 0))  # El desplazamiento en el eje X
        except (ValueError, TypeError):
            return Response(
                {"error": "Se requieren valores numéricos para 'x' y 'bias'"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        # 2. Aplicar la función Sigmoide con desplazamiento
        # Fórmula: 1 / (1 + e^-(x - bias))
        sigmoid_value = 1 / (1 + np.exp(-(x_input - bias)))

        # 3. Determinar la clase (Separabilidad)
        # Usamos 0.5 como umbral estándar
        category = (
            "Clase 1 (Positiva)" if sigmoid_value >= 0.5 else "Clase 0 (Negativa)"
        )

        return Response(
            {
                "input_x": x_input,
                "bias_shift": bias,
                "sigmoid_probability": round(sigmoid_value, 4),
                "classification": category,
                "note": f"El centro de la curva (0.5) está ahora en x={bias}",
            },
            status=status.HTTP_200_OK,
        )
