from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('detector.urls')),
    path('api/', include('dashboard.urls')),
    path('', include('dashboard.urls')),
]