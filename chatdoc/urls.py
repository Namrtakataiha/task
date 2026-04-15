from django.urls import path
from .views import HomeView, UploadView, AskView

urlpatterns = [
    path("", HomeView.as_view(), name="home"),
    path("upload/", UploadView.as_view(), name="upload"),
    path("ask/", AskView.as_view(), name="ask"),
]
