from docling.document_converter import DocumentConverter
# from .agent.prompt import *


file_path = "data/Medical_book.pdf"
converter = DocumentConverter()
result = converter.convert(file_path)
final_text = str(result.document.export_to_markdown())
# print(final_text[:1000]) 
with open("data/final_text.txt", "w") as f:
    f.write(final_text)
print("Done!")