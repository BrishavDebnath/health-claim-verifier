# CPU image of the app, built from this checkout.
#   docker build -t health-claim-verifier .
#   docker run -p 8501:8501 health-claim-verifier
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt deploy/constraints.txt ./
RUN pip install --no-cache-dir --user torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt -c constraints.txt

COPY --chown=user . .
RUN python tools/fetch_models.py && python build_database.py --force

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
