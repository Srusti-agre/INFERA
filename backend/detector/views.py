from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from core.ml import predict
from core.firebase import save_scan_result


def extract_features(platform, raw_data):
    return {
        'follower_count':      raw_data.get('follower_count', raw_data.get('followers', 0)),
        'following_count':     raw_data.get('following_count', raw_data.get('following', 0)),
        'account_age_days':    raw_data.get('account_age_days', 0),
        'posts_per_week':      raw_data.get('posts_per_week', 0.0),
        'has_profile_picture': 1 if raw_data.get('profile_pic_url') or raw_data.get('profile_picture') else 0,
        'has_bio':             1 if raw_data.get('biography') or raw_data.get('bio') or raw_data.get('about') else 0,
        'bio_length':          len(str(raw_data.get('biography') or raw_data.get('bio') or '')),
        'engagement_rate':     raw_data.get('engagement_rate', 0.0),
        'avg_caption_length':  raw_data.get('avg_caption_length', 0),
        'emoji_ratio':         raw_data.get('emoji_ratio', 0.0),
        'url_in_bio':          1 if raw_data.get('external_url') or raw_data.get('website') else 0,
        'spam_keyword_score':  raw_data.get('spam_keyword_score', 0.0),
        'total_posts':         raw_data.get('total_posts', raw_data.get('posts', 0)),
    }


class AnalyseProfileView(APIView):
    def post(self, request):
        platform     = request.data.get('platform', '').lower()
        username     = request.data.get('username', '')
        profile_data = request.data.get('profile_data', {})

        if not platform or not username:
            return Response(
                {'error': 'platform and username are required'},
                status=status.HTTP_400_BAD_REQUEST
            )

        features = extract_features(platform, profile_data)
        result   = predict(features)
        doc_id   = save_scan_result(platform, username, {
            **result, 'username': username, 'platform': platform
        })

        return Response({
            'platform':   platform,
            'username':   username,
            'prediction': result,
            'saved_id':   doc_id,
        })


class HealthView(APIView):
    def get(self, request):
        return Response({'status': 'ok'})
