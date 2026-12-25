ARG PYTHON_BASE_IMAGE=python:3.11-slim
FROM ${PYTHON_BASE_IMAGE} AS native-build
WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY src/native /src/src/native
COPY tools/build_native.py /src/tools/build_native.py
RUN mkdir -p /src/src/factorpool /out \
    && python3 /src/tools/build_native.py \
    && cp /src/src/factorpool/_factorpool_native*.so /out/_factorpool_native.so \
    && cp /src/src/factorpool/_factorpool_market*.so /out/_factorpool_market.so

FROM maven:3.9-eclipse-temurin-17 AS java-build
WORKDIR /src
COPY backend/pom.xml ./pom.xml
COPY shared/contracts ./contracts
COPY backend/src ./src
RUN --mount=type=cache,target=/root/.m2 mvn -q -DskipTests package

FROM eclipse-temurin:17-jre AS jre-base

FROM ${PYTHON_BASE_IMAGE} AS research-runtime
WORKDIR /opt/factorpool
RUN groupadd -g 1000 factorpool && useradd -u 1000 -g 1000 -m -s /bin/sh factorpool
RUN --mount=type=cache,target=/root/.cache/pip python3 -m pip install --no-cache-dir \
    'psycopg[binary]==3.2.13' 'grpcio==1.76.0' 'protobuf==6.33.0' 'redis==7.0.1' 'lz4==4.4.5' \
    'numpy>=1.26' 'pandas>=2.2' 'pyarrow>=15.0' 'openpyxl>=3.1'
COPY src/native/NUMPY-LICENSE /opt/factorpool/NUMPY-LICENSE
COPY src/factorpool /opt/factorpool/src/factorpool
COPY src/examples /opt/factorpool/src/examples
COPY services /opt/factorpool/services
COPY backend/src/main/resources/schema.sql /opt/factorpool/schema.sql
COPY tools/docker/build-info.json /opt/factorpool/build-info.json
COPY --from=native-build /out/_factorpool_native.so /opt/factorpool/native/_factorpool_native.so
COPY --from=native-build /out/_factorpool_market.so /opt/factorpool/native/_factorpool_market.so
COPY --from=native-build /out/_factorpool_native.so /opt/factorpool/src/factorpool/_factorpool_native.so
COPY --from=native-build /out/_factorpool_market.so /opt/factorpool/src/factorpool/_factorpool_market.so
ENV SERVER_PORT=8080 \
    PYTHONPATH=/opt/factorpool:/opt/factorpool/src:/opt/factorpool/native \
    FACTORPOOL_BUILD_INFO=/opt/factorpool/build-info.json \
    PYTHONDONTWRITEBYTECODE=1
RUN python3 -c "import factorpool, factorpool._factorpool_native, factorpool._factorpool_market; print('native runtime OK')"
USER 1000:1000

FROM research-runtime AS worker
EXPOSE 8091
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
 CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8091/health',timeout=3)" || exit 1
ENTRYPOINT ["python3","-m","services.worker_service.worker"]

FROM research-runtime AS backend
USER 0:0
COPY --from=jre-base /opt/java/openjdk /opt/java/openjdk
COPY --from=java-build /src/target/factorpool-0.1.0.jar /opt/factorpool/backend.jar
USER 1000:1000
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
 CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/actuator/health',timeout=3)" || exit 1
ENTRYPOINT ["/opt/java/openjdk/bin/java","-Xmx512m","-jar","/opt/factorpool/backend.jar"]
