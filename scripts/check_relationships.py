from sqlalchemy import inspect

from src.models import (
    User,
    Movie,
    Genre,
    MovieGenre,
    Interaction,
    SimulationRun,
    DatasetVersion,
    DatasetInteraction,
    ModelRun,
)

models = [
    User,
    Movie,
    Genre,
    MovieGenre,
    Interaction,
    SimulationRun,
    DatasetVersion,
    DatasetInteraction,
    ModelRun,
]

for model in models:
    mapper = inspect(model)

    print(f"\n{mapper.local_table.fullname}")

    for relationship in mapper.relationships:
        print(
            f"  - {relationship.key}: "
            f"target={relationship.mapper.class_.__name__}, "
            f"uselist={relationship.uselist}, "
            f"back_populates={relationship.back_populates}"
        )