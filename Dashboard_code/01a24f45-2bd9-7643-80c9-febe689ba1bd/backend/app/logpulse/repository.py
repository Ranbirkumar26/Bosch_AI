from __future__ import annotations

from dataclasses import dataclass, field

from backend.app.logpulse.schemas import DatasetRecord, EvaluationResponse


@dataclass
class Repository:
    datasets: dict[str, DatasetRecord] = field(default_factory=dict)
    evaluations: dict[str, EvaluationResponse] = field(default_factory=dict)

    def put_dataset(self, dataset: DatasetRecord) -> None:
        self.datasets[dataset.id] = dataset

    def get_dataset(self, dataset_id: str) -> DatasetRecord | None:
        return self.datasets.get(dataset_id)

    def put_evaluation(self, evaluation: EvaluationResponse) -> None:
        self.evaluations[evaluation.evaluationId] = evaluation

    def get_evaluation(self, evaluation_id: str) -> EvaluationResponse | None:
        return self.evaluations.get(evaluation_id)


repository = Repository()
