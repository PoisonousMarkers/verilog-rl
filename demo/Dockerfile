# Hugging Face Space (Docker SDK) or any container host. Ubuntu 24.04 gives the same Icarus 12 / Yosys 0.33
# as the training box and CI, so LUT counts match the paper numbers exactly.
#   docker build -t verilog-rl-demo -f demo/Dockerfile .     (from the repo root)
#   docker run -p 7860:7860 -e VRL_BACKEND=mock verilog-rl-demo
FROM ubuntu:24.04

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv iverilog yosys ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the container as uid 1000
RUN (userdel -r ubuntu 2>/dev/null || true) && useradd -m -u 1000 user
USER 1000
ENV HOME=/home/user PATH=/home/user/venv/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

RUN python3 -m venv /home/user/venv && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url ${TORCH_INDEX}
COPY --chown=1000 demo/requirements.txt demo/requirements.txt
RUN pip install --no-cache-dir -r demo/requirements.txt

COPY --chown=1000 vrl vrl
COPY --chown=1000 demo demo

EXPOSE 7860
CMD ["python3", "demo/app.py"]
