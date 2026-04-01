from django.urls import path
from .views import AnalyseProfileView, HealthView

urlpatterns = [
    path("analyse/", AnalyseProfileView.as_view(), name="analyse"),
    path("health/", HealthView.as_view(), name="health"),
]
