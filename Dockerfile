FROM continuumio/miniconda3:latest

WORKDIR /app

# Install dependencies using conda
COPY environment.yml .
RUN conda env create -f environment.yml

# Copy source code
COPY src/ ./src/

# Make RUN commands use the new environment
SHELL ["conda", "run", "-n", "mlops-drift-detection", "/bin/bash", "-c"]

ENV PATH /opt/conda/envs/mlops-drift-detection/bin:$PATH
ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["conda", "run", "--no-capture-output", "-n", "mlops-drift-detection", "uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
