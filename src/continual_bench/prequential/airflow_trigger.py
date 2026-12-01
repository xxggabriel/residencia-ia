"""Airflow triggerer-side status polling for a Step Functions Standard execution."""

import asyncio

from airflow.triggers.base import BaseTrigger, TriggerEvent


class BenchmarkExecutionTrigger(BaseTrigger):
    def __init__(self, reference: dict, interval: int = 20):
        super().__init__()
        self.reference = reference
        self.interval = interval

    def serialize(self):
        return (
            "continual_bench.prequential.airflow_trigger.BenchmarkExecutionTrigger",
            {
                "reference": self.reference,
                "interval": self.interval,
            },
        )

    async def run(self):
        from continual_bench.infrastructure.aws.session import client
        from continual_bench.prequential.launch import describe_execution

        states = await asyncio.to_thread(client, "stepfunctions", region_name=self.reference["region"])
        while True:
            status = await asyncio.to_thread(describe_execution, self.reference, states=states)
            if not status["running"]:
                yield TriggerEvent(status)
                return
            await asyncio.sleep(self.interval)
