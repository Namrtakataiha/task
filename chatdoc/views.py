from django.shortcuts import render
from django.http import JsonResponse
from django.views import View
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator

from .models import UploadedDocument
from .pdf_reader import get_text_chunks
from .search import create_search_index, find_relevant_chunks
from .answering import find_answer

# stores chunks and search index in memory while server is running
# key = session_id string, value = { chunks, index }
document_store = {}


# main page - shows the upload and chat UI
class HomeView(View):
    def get(self, request):
        return render(request, "index.html")


# handles pdf upload, returns session_id as JSON
@method_decorator(csrf_exempt, name="dispatch")
class UploadView(View):
    def post(self, request):
        file = request.FILES.get("file")

        if not file:
            return JsonResponse({"error": "No file uploaded."}, status=400)

        if not file.name.endswith(".pdf"):
            return JsonResponse({"error": "Please upload a PDF file."}, status=400)

        pdf_bytes = file.read()
        chunks = get_text_chunks(pdf_bytes)

        if not chunks:
            return JsonResponse({"error": "Could not read text from this PDF."}, status=400)

        index = create_search_index(chunks)

        # save to database
        doc = UploadedDocument.objects.create(
            filename=file.name,
            chunks_count=len(chunks)
        )

        session_id = str(doc.session_id)
        document_store[session_id] = {
            "chunks": chunks,
            "index": index
        }

        return JsonResponse({
            "session_id": session_id,
            "filename": file.name,
            "chunks_count": len(chunks)
        })


# handles question and returns answer as JSON
@method_decorator(csrf_exempt, name="dispatch")
class AskView(View):
    def post(self, request):
        import json
        body = json.loads(request.body)

        session_id = body.get("session_id", "")
        question = body.get("question", "").strip()

        if not session_id:
            return JsonResponse({"error": "session_id is required."}, status=400)

        if not question:
            return JsonResponse({"error": "Please enter a question."}, status=400)

        if session_id not in document_store:
            return JsonResponse({"error": "Session not found. Please upload a PDF first."}, status=404)

        data = document_store[session_id]
        relevant_chunks = find_relevant_chunks(question, data["chunks"], data["index"])
        result = find_answer(question, relevant_chunks)

        return JsonResponse({
            "question": question,
            "answer": result["answer"],
            "confidence": result["score"],
            "source_context": result["context"]
        })
