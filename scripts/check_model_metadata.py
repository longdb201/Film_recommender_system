from src.models import Base

print("Registered SQLAlchemy models:")

for table_name, table in sorted(Base.metadata.tables.items()):
    print(f"\n{table_name}")

    for column in table.columns:
        print(
            f"  - {column.name}: "
            f"{column.type}, "
            f"nullable={column.nullable}, "
            f"primary_key={column.primary_key}"
        )