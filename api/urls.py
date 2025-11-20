from django.urls import path
from .views import SigmoidShiftView, SigmoidPlotView, SigmoidDashboardView # <--- Agregamos la nueva clase

urlpatterns = [
    path('sigmoid-shift/', SigmoidShiftView.as_view(), name='sigmoid_shift'),
    path('sigmoid-plot/', SigmoidPlotView.as_view(), name='sigmoid_plot'),
    
    # Nueva ruta para el dashboard
    path('dashboard/', SigmoidDashboardView.as_view(), name='sigmoid_dashboard'),
]