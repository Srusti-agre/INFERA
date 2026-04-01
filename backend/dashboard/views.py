from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from core.firebase import get_recent_scans, get_stats


def dashboard_view(request):
    return render(request, 'dashboard/index.html')


class StatsAPIView(APIView):
    def get(self, request):
        return Response(get_stats())


class RecentScansAPIView(APIView):
    def get(self, request):
        limit = int(request.query_params.get('limit', 50))
        return Response(get_recent_scans(limit=limit))