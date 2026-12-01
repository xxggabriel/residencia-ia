FROM apache/airflow:3.3.2-python3.12
# Airflow and its providers stay in the upstream constrained environment.
COPY dags /opt/airflow/dags
COPY src/continual_bench/application/project_suite.py /opt/airflow/shared/continual_bench/application/project_suite.py
COPY src/continual_bench/prequential/launch.py src/continual_bench/prequential/airflow_trigger.py /opt/airflow/shared/continual_bench/prequential/
COPY src/continual_bench/infrastructure/aws/session.py /opt/airflow/shared/continual_bench/infrastructure/aws/
ENV PYTHONPATH=/opt/airflow/shared
COPY configs/base/tracking.yaml /opt/airflow/configs/base/tracking.yaml
COPY src/continual_bench/observability/events.py src/continual_bench/observability/airflow_logs.py src/continual_bench/observability/graylog.py /opt/airflow/shared/continual_bench/observability/
