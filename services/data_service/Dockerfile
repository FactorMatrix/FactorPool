ARG PYTHON_BASE_IMAGE=python:3.11-slim
FROM ${PYTHON_BASE_IMAGE} AS market-build
WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY src/native /src/src/native
COPY tools/build_native.py /src/tools/build_native.py
RUN mkdir -p /src/src/factorpool /out \
    && python3 -c "import sysconfig, subprocess; inc=sysconfig.get_path('include'); subprocess.run(['g++','-O3','-fno-math-errno','-std=c++20','-shared','-fPIC','-Wall','-Wextra',f'-I{inc}','-I/src/src/native/market','/src/src/native/market/market.cpp','/src/src/native/binding/market.cpp','-o','/out/_factorpool_market.so'], check=True)"

FROM ${PYTHON_BASE_IMAGE}
WORKDIR /opt/factorpool
RUN groupadd -g 1000 factorpool && useradd -u 1000 -g 1000 -m -s /bin/sh factorpool
RUN --mount=type=cache,target=/root/.cache/pip python3 -m pip install --no-cache-dir \
    'psycopg[binary]==3.2.13' 'grpcio==1.76.0' 'protobuf==6.33.0' 'redis==7.0.1' 'lz4==4.4.5' \
    'numpy>=1.26' 'pandas>=2.2' 'pyarrow>=15.0' 'openpyxl>=3.1'
COPY services/data_service /opt/factorpool/services/data_service
COPY src/factorpool /opt/factorpool/src/factorpool
COPY --from=market-build /out/_factorpool_market.so /opt/factorpool/native/_factorpool_market.so
COPY --from=market-build /out/_factorpool_market.so /opt/factorpool/src/factorpool/_factorpool_market.so
COPY tools/docker/build-info.json /opt/factorpool/build-info.json
ENV PYTHONPATH=/opt/factorpool:/opt/factorpool/src:/opt/factorpool/native \
    PYTHONDONTWRITEBYTECODE=1 \
    FACTORPOOL_BUILD_INFO=/opt/factorpool/build-info.json
USER 1000:1000
EXPOSE 50051
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
 CMD python3 -m services.data_service.app --health || exit 1
ENTRYPOINT ["python3","-m","services.data_service.app"]
