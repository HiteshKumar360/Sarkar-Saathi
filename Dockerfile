FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY app ./app
COPY .streamlit ./.streamlit
COPY ui.py .
ENV PYTHONPATH=/srv/app
ENV HF_DATASET=Hitesh-Ka4/govschemes
EXPOSE 8501
CMD ["sh", "-c", "[ -f index/schemes.faiss ] || python app/ingest.py; streamlit run ui.py --server.port=8501 --server.address=0.0.0.0"]