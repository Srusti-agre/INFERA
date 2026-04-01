from django.urls import path
from .views import dashboard_view, StatsAPIView, RecentScansAPIView

urlpatterns = [
    path('', dashboard_view, name='dashboard'),
    path('stats/', StatsAPIView.as_view(), name='stats'),
    path('scans/', RecentScansAPIView.as_view(), name='scans'),
]