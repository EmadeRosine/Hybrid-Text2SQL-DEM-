from app.models.local import QwenLocalModel

model = QwenLocalModel(
    model_id="Qwen/Qwen2.5-0.5B-Instruct"
)

print("Loading Qwen...")

model.load()

question = """
Database schema:
Students(student_id, name, level, department_id)

Question:
List the names of all students in Level 200.
"""

result = model.generate_with_metadata(question)

print("\nGenerated SQL:")
print(result["text"])

print("\nInference information:")
print(result)